package scheduler

import (
	"context"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/querynodev2/collector"
	"github.com/milvus-io/milvus/pkg/v2/metrics"
	"github.com/milvus-io/milvus/pkg/v2/util/conc"
	"github.com/milvus-io/milvus/pkg/v2/util/contextutil"
	"github.com/milvus-io/milvus/pkg/v2/util/merr"
	"github.com/milvus-io/milvus/pkg/v2/util/metricsinfo"
	"github.com/milvus-io/milvus/pkg/v2/util/paramtable"
)

func configureRequeryPoolTest(t *testing.T) {
	paramtable.Init()
	// Keep test configuration isolated from other scheduler tests.
	pt := &paramtable.ComponentParam{}
	base := paramtable.NewBaseTable(paramtable.SkipRemote(true))
	t.Cleanup(base.Manager().Close)
	pt.Init(base)
	getParams := mockey.Mock(paramtable.Get).Return(pt).Build()
	t.Cleanup(func() { getParams.UnPatch() })
	cfg := &pt.QueryNodeCfg
	for key, value := range map[string]string{
		cfg.MaxReadConcurrency.Key:   "0.001", // Clamped to one worker.
		cfg.MaxUnsolvedQueueSize.Key: "1",
		cfg.MaxQueueWaitRatio.Key:    "0",
	} {
		require.NoError(t, pt.Save(key, value))
		t.Cleanup(func() { require.NoError(t, pt.Reset(key)) })
	}
}

func TestRequeryPoolAggregateCounters(t *testing.T) {
	configureRequeryPoolTest(t)
	s := NewScheduler(schedulePolicyNameUserTaskPolling).(*scheduler)
	defer s.Stop()
	require.IsType(t, newUserTaskPollingPolicy(), s.policy)
	s.regularCounter.updateWaitingTaskCounter(2, 7)
	s.requeryCounter.updateWaitingTaskCounter(3, 3)
	require.EqualValues(t, 5, s.GetWaitingTaskTotal())
	require.EqualValues(t, 10, s.GetWaitingTaskTotalNQ())
	s.setupReadyLenMetric()
	require.EqualValues(t, 5, collector.Counter.Get(metricsinfo.ReadyQueueType))
	require.Equal(t, float64(5), testutil.ToFloat64(metrics.QueryNodeReadTaskReadyLen.WithLabelValues(paramtable.GetStringNodeID())))
	require.Equal(t, float64(10), testutil.ToFloat64(metrics.QueryNodeReadTaskReadyNQ.WithLabelValues(paramtable.GetStringNodeID())))
	s.regularCounter.updateWaitingTaskCounter(-2, -7)
	s.requeryCounter.updateWaitingTaskCounter(-3, -3)
}

func TestRequeryPoolUsesSharedQueueSizeSetting(t *testing.T) {
	configureRequeryPoolTest(t)
	pt := paramtable.Get()
	s := NewScheduler(schedulePolicyNameFIFO).(*scheduler)
	t.Cleanup(func() {
		s.Start()
		s.Stop()
	})
	add := func(label string) error {
		task := newMockTask(mockTaskConfig{ctx: contextutil.WithQueryLabel(context.Background(), label), executeCost: time.Nanosecond})
		errCh := make(chan error, 1)
		s.consumeRecvChan(addTaskReq{task: task, err: errCh}, 1, time.Now())
		return <-errCh
	}
	for _, label := range []string{metrics.QueryLabel, metrics.ReQueryLabel} {
		require.NoError(t, add(label), "each queue has its own waiting capacity")
		require.ErrorIs(t, add(label), merr.ErrServiceTooManyRequests)
	}
	require.NoError(t, pt.Save(pt.QueryNodeCfg.MaxUnsolvedQueueSize.Key, "2"))
	for _, label := range []string{metrics.QueryLabel, metrics.ReQueryLabel} {
		require.NoError(t, add(label), "both queues must observe the updated setting")
		require.ErrorIs(t, add(label), merr.ErrServiceTooManyRequests)
	}
}

func TestRequeryPoolAdmissionCleansOnlyItsQueue(t *testing.T) {
	configureRequeryPoolTest(t)
	s := NewScheduler(schedulePolicyNameFIFO).(*scheduler)
	t.Cleanup(func() {
		s.Start()
		s.Stop()
	})
	now := time.Now()
	add := func(task Task) {
		errCh := make(chan error, 1)
		keepConsuming := s.admitTask(addTaskReq{task: task, err: errCh}, 1, now)
		require.NoError(t, <-errCh)
		require.False(t, keepConsuming, "accepted task fills this queue's last slot")
	}
	regular := newMockTask(mockTaskConfig{ctx: contextutil.WithQueryLabel(context.Background(), metrics.QueryLabel), nq: 7, executeCost: time.Nanosecond})
	add(regular)
	ctx, cancel := context.WithCancel(contextutil.WithQueryLabel(context.Background(), metrics.ReQueryLabel))
	defer cancel()
	expired := newMockTask(mockTaskConfig{ctx: ctx, nq: 3, executeCost: time.Nanosecond}).(*MockTask)
	add(expired)
	cancel()
	allBefore := readTaskQueueDurationCount(readTaskQueueOutcomeExpired)

	add(newMockTask(mockTaskConfig{ctx: contextutil.WithQueryLabel(context.Background(), metrics.ReQueryLabel), nq: 5, executeCost: time.Nanosecond}))
	select {
	case err := <-expired.notifier:
		require.ErrorIs(t, err, context.Canceled)
	default:
		t.Fatal("expired Requery was not completed during admission cleanup")
	}
	require.EqualValues(t, 1, s.regularCounter.GetWaitingTaskTotal())
	require.EqualValues(t, 7, s.regularCounter.GetWaitingTaskTotalNQ())
	require.EqualValues(t, 1, s.requeryCounter.GetWaitingTaskTotal())
	require.EqualValues(t, 5, s.requeryCounter.GetWaitingTaskTotalNQ())
	require.Equal(t, allBefore+1, readTaskQueueDurationCount(readTaskQueueOutcomeExpired))
}

func TestRequeryPoolUsesUnlimitedQueueSizeSetting(t *testing.T) {
	for _, limit := range []string{"0", "-1"} {
		t.Run(limit, func(t *testing.T) {
			configureRequeryPoolTest(t)
			pt := paramtable.Get()
			require.NoError(t, pt.Save(pt.QueryNodeCfg.MaxUnsolvedQueueSize.Key, limit))
			s := NewScheduler(schedulePolicyNameFIFO).(*scheduler)
			t.Cleanup(func() {
				s.Start()
				s.Stop()
			})
			add := func(label string) error {
				task := newMockTask(mockTaskConfig{ctx: contextutil.WithQueryLabel(context.Background(), label), executeCost: time.Nanosecond})
				errCh := make(chan error, 1)
				s.consumeRecvChan(addTaskReq{task: task, err: errCh}, 1, time.Now())
				return <-errCh
			}
			for i := 0; i < 1024; i++ {
				require.NoError(t, add(metrics.QueryLabel))
				require.NoError(t, add(metrics.ReQueryLabel))
			}
			for _, label := range []string{metrics.QueryLabel, metrics.ReQueryLabel} {
				require.NoError(t, add(label), "both queues keep unlimited admission beyond 1024 waiting tasks")
			}
		})
	}
}

func TestRequeryPoolStopDrainsBothQueues(t *testing.T) {
	configureRequeryPoolTest(t)
	s := NewScheduler(schedulePolicyNameFIFO).(*scheduler)
	var tasks []*MockTask
	// Seed both queues before starting, including different NQs so drain must
	// account for each task rather than reusing the previous head's NQ.
	for _, label := range []string{metrics.QueryLabel, metrics.ReQueryLabel} {
		handleAddTask := s.handleAddRegularTaskRequest
		if label == metrics.ReQueryLabel {
			handleAddTask = s.handleAddRequeryTaskRequest
		}
		for _, nq := range []int64{1, 3, 5} {
			task := newMockTask(mockTaskConfig{ctx: contextutil.WithQueryLabel(context.Background(), label), nq: nq, executeCost: time.Nanosecond}).(*MockTask)
			errCh := make(chan error, 1)
			handleAddTask(addTaskReq{task: task, err: errCh}, 0, time.Now())
			require.NoError(t, <-errCh)
			tasks = append(tasks, task)
		}
	}
	s.Start()
	s.Stop()
	for _, task := range tasks {
		select {
		case err := <-task.notifier:
			require.NoError(t, err)
		case <-time.After(5 * time.Second):
			t.Fatal("accepted task lost during drain")
		}
	}
	require.Zero(t, s.GetWaitingTaskTotal())
	require.Zero(t, s.GetWaitingTaskTotalNQ())
	require.Zero(t, collector.Counter.Get(metricsinfo.ReadyQueueType))
	require.Error(t, s.Add(newMockTask(mockTaskConfig{})))
}

// Both task kinds may use every worker. Once saturated, queued Requery must
// overtake regular work when a worker completes, without an extra reserved pool.
func TestSharedPoolRequeryPriority(t *testing.T) {
	for _, label := range []string{metrics.QueryLabel, metrics.ReQueryLabel} {
		t.Run(label, func(t *testing.T) {
			configureRequeryPoolTest(t)
			pt := paramtable.Get()
			require.NoError(t, pt.Save(pt.QueryNodeCfg.MaxUnsolvedQueueSize.Key, "16"))
			s := NewScheduler(schedulePolicyNameFIFO).(*scheduler)
			s.pool.Release()
			s.pool = conc.NewPool[any](3, conc.WithPreAlloc(true))
			s.Start()
			release := make(chan struct{})
			t.Cleanup(func() { close(release); s.Stop() })
			started := make(chan struct{}, 4)
			for i := 0; i < 3; i++ {
				require.NoError(t, s.Add(newMockTask(mockTaskConfig{
					ctx: contextutil.WithQueryLabel(context.Background(), label), executeCost: time.Nanosecond,
					execution: func(context.Context) error { started <- struct{}{}; <-release; return nil },
				})))
			}
			for i := 0; i < 3; i++ {
				select {
				case <-started:
				case <-time.After(5 * time.Second):
					t.Fatal("a task kind could not use all three shared workers")
				}
			}
			order := make(chan string, 4)
			add := func(name, label string, ctx context.Context) *MockTask {
				task := newMockTask(mockTaskConfig{
					ctx: contextutil.WithQueryLabel(ctx, label), executeCost: time.Nanosecond,
					execution: func(context.Context) error { order <- name; return nil },
				}).(*MockTask)
				require.NoError(t, s.Add(task))
				return task
			}
			add("regular", metrics.QueryLabel, context.Background())
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			canceled := add("canceled", metrics.ReQueryLabel, ctx)
			cancel()
			add("requery1", metrics.ReQueryLabel, context.Background())
			add("requery2", metrics.ReQueryLabel, context.Background())
			select {
			case name := <-order:
				t.Fatalf("task %s exceeded shared worker capacity", name)
			default:
			}
			// Only one worker becomes available; the other two remain occupied.
			release <- struct{}{}
			for _, expected := range []string{"requery1", "requery2", "regular"} {
				select {
				case name := <-order:
					require.Equal(t, expected, name)
				case <-time.After(5 * time.Second):
					t.Fatal("queued task did not execute")
				}
			}
			require.ErrorIs(t, canceled.Wait(), context.Canceled)
			require.Eventually(t, func() bool { return s.GetWaitingTaskTotal() == 0 }, time.Second, time.Millisecond)
		})
	}
}
