"""nnU-Net entry points adapted to the UNABIA container (docs/66, deviation 6).

Two properties of that container break stock nnU-Net 2.8.1, and neither is ours to change:
- its AppArmor policy denies signals between processes, so ``Pool.terminate`` raises PermissionError;
- /dev/shm is 64 MB, too small for the batches that multiprocess data augmentation shares.

So nothing here sends signals or shares batches between processes: pools are closed and joined, and
training augments in threads of the same process. Data, transforms, sampling and optimisation are
the stock ones. A training cannot be killed there either, hence the STOP file checked every epoch.

Usage: nnunet_entry.py {plan,train,predict} <stock nnU-Net arguments>
"""
from __future__ import annotations

import os
import queue
import sys
import threading
from copy import deepcopy
from multiprocessing import pool as mp_pool
from pathlib import Path

STOP_EXIT_CODE = 75
N_THREADS = int(os.environ.get("DA_THREADS", "3"))
# Training: 0 selects nnU-Net's in-process loader, replaced below. Planning needs a positive number.
os.environ["nnUNet_n_proc_DA"] = "0" if sys.argv[1:2] == ["train"] else "4"


def _close_and_join(self, exc_type, exc_val, exc_tb):
    """Pool.__exit__ without terminate(): idle workers leave by themselves after close()."""
    self.close()
    self.join()


mp_pool.Pool.__exit__ = _close_and_join


class ThreadedAugmenter:
    """Drop-in for SingleThreadedAugmenter: N threads, each with its own copy of the loader."""

    def __init__(self, data_loader, transform):
        if transform is not None:
            raise ValueError("nnU-Net 2.8.1 applies transforms inside the loader")
        self._q: queue.Queue = queue.Queue(maxsize=max(4, 2 * N_THREADS))
        for _ in range(max(1, N_THREADS)):
            threading.Thread(target=self._work, args=(deepcopy(data_loader),), daemon=True).start()

    def _work(self, loader) -> None:
        try:
            while True:
                self._q.put(next(loader))
        except BaseException as exc:  # surface loader errors in the training thread
            self._q.put(exc)

    def __iter__(self):
        return self

    def __next__(self):
        item = self._q.get()
        if isinstance(item, BaseException):
            raise RuntimeError("data loading thread failed") from item
        return item


def _train() -> None:
    from nnunetv2.run.run_training import run_training_entry
    from nnunetv2.training.nnUNetTrainer import nnUNetTrainer as module

    module.SingleThreadedAugmenter = ThreadedAugmenter
    trainer = module.nnUNetTrainer
    stock_epoch_end = trainer.on_epoch_end
    stop_file = Path(os.environ["STOP_FILE"]) if os.environ.get("STOP_FILE") else None

    def on_epoch_end(self):
        stock_epoch_end(self)
        if stop_file is not None and stop_file.exists() and self.current_epoch < self.num_epochs:
            # stock on_epoch_end already advanced current_epoch and save_checkpoint stores it + 1
            self.current_epoch -= 1
            self.save_checkpoint(os.path.join(self.output_folder, "checkpoint_latest.pth"))
            self.current_epoch += 1
            self.print_to_log_file(f"STOP file found, checkpoint saved at epoch {self.current_epoch}")
            sys.stdout.flush()
            os._exit(STOP_EXIT_CODE)

    def skip_final_validation(self, save_probabilities: bool = False):
        self.print_to_log_file("Final validation skipped: the protocol evaluates validation itself")

    trainer.on_epoch_end = on_epoch_end
    trainer.perform_actual_validation = skip_final_validation
    run_training_entry()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("plan", "train", "predict"):
        raise SystemExit(__doc__)
    command = sys.argv.pop(1)
    if command == "plan":
        from nnunetv2.experiment_planning.plan_and_preprocess_entrypoints import plan_and_preprocess_entry
        plan_and_preprocess_entry()
    elif command == "train":
        _train()
    else:
        from nnunetv2.inference.predict_from_raw_data import predict_entry_point
        sys.argv += ["-npp", "0", "-nps", "0"]  # stock sequential mode, no worker processes
        predict_entry_point()


if __name__ == "__main__":
    main()
