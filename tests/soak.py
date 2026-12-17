"""Host tests for the timed workloads in tools/bench-pg and tools/bench-alpine."""

import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import e2e_common as ec


class SoakTests(unittest.TestCase):
    def setUp(self):
        self.vm = Mock(pid=os.getpid())
        self.vm.poll.return_value = None

    def test_completes_last_batch_and_samples_periodically(self):
        batch = Mock()
        with patch.object(ec.time, "monotonic", side_effect=[0, 5, 35, 65, 95]), \
                patch.object(sys, "stderr", new_callable=io.StringIO) as log:
            result = ec.run_soak(self.vm, 90, batch)
        self.assertEqual(batch.call_count, 4)
        self.assertEqual(result["batches"], 4)
        self.assertEqual(result["seconds"], 95)
        self.assertGreater(result["open_fds"], 0)
        self.assertEqual(len(log.getvalue().splitlines()), 3)

    def test_propagates_errors_and_early_shutdown(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            ec.run_soak(self.vm, 1, Mock(side_effect=ValueError("mismatch")))
        self.vm.poll.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "guest exited"):
            ec.run_soak(self.vm, 1, Mock())


if __name__ == "__main__":
    unittest.main()
