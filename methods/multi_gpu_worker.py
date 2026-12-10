import os
import sys
import time
import copy
import traceback


class CpuPseudoSelectorHelper:
    # Lightweight pure-CPU proxy to run FedCoPL pseudo-label selection without loading CLIP on GPU.

    def __init__(self, config, classes):
        self.config = config
        self.classes = classes
        self.device = "cpu"

    def _get_gt_label(self, impath, dtype, selector):
        from methods.unsupervised_learning_new.fedcopl import FedCoPL
        return FedCoPL._get_gt_label(self, impath, dtype, selector)

    def _create_training_dataset_single_hard(self, *args, **kwargs):
        from methods.unsupervised_learning_new.fedcopl import FedCoPL
        return FedCoPL._create_training_dataset_single_hard(self, *args, **kwargs)

    def create_training_dataset_prototype(self, *args, **kwargs):
        from methods.unsupervised_learning_new.fedcopl import FedCoPL
        return FedCoPL.create_training_dataset_prototype(self, *args, **kwargs)


def gpu_worker_main(worker_idx, gpu_id, task_queue, result_queue, worker_init_cfg):
    try:
        # Must isolate GPU BEFORE importing torch
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        repo_dir = worker_init_cfg["repo_dir"]
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)

        import logging
        import warnings
        import torch

        torch.set_num_threads(1)
        warnings.filterwarnings("ignore", message=".*lr_scheduler\\.step.*")
        warnings.filterwarnings("ignore", message=".*epoch parameter.*")
        _lvl_name = os.environ.get("WORKER_LOG_LEVEL", "INFO").upper()
        _lvl = getattr(logging, _lvl_name, logging.INFO)
        logging.basicConfig(
            level=_lvl,
            format=f"%(asctime)s - [GPU {gpu_id}] - %(levelname)s - %(message)s",
            stream=sys.stdout,
            force=True,
        )

        from utils import (
            Config,
            dataset_object,
            become_deterministic,
            monitor_and_accelerate,
            InstanceSelector,
        )
        from data.dataset import preload_ram_image_cache
        from methods.unsupervised_learning_new import FedCoPL
        import methods.unsupervised_learning_new.fedcopl as fedcopl_mod

        obj_conf = Config(worker_init_cfg["obj_conf_dict"])
        become_deterministic(obj_conf.OPTIM_SEED)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        classes = worker_init_cfg["classes"]
        dict_classes = worker_init_cfg["dict_classes"]
        label_to_idx = worker_init_cfg["label_to_idx"]
        data_folder = worker_init_cfg["data_folder"]
        DatasetObject = dataset_object(obj_conf.DATASET_NAME)

        train_dataset_fed = {}
        test_dataset_fed = {}
        all_paths = []
        UL_fed_train_files = worker_init_cfg["UL_fed_train_files"]
        UL_fed_train_lbs_true = worker_init_cfg["UL_fed_train_lbs_true"]
        UL_fed_test_files = worker_init_cfg["UL_fed_test_files"]
        UL_fed_test_lbs = worker_init_cfg["UL_fed_test_lbs"]

        for c in range(obj_conf.client_num):
            train_dataset_fed[c] = DatasetObject(
                UL_fed_train_files[c],
                data_folder,
                transform=None,
                augmentations=None,
                train=True,
                labels=UL_fed_train_lbs_true[c],
                label_map=label_to_idx,
            )
            test_dataset_fed[c] = DatasetObject(
                UL_fed_test_files[c],
                data_folder,
                transform=None,
                augmentations=None,
                train=False,
                labels=UL_fed_test_lbs[c],
                label_map=label_to_idx,
            )
            all_paths.extend(train_dataset_fed[c].filepaths)
            all_paths.extend(test_dataset_fed[c].filepaths)

        n_cached = preload_ram_image_cache(all_paths)

        local_trainer = FedCoPL(obj_conf, label_to_idx, device=device, **dict_classes)
        local_trainer.define_model(obj_conf, local_trainer.clip_model, classes)

        init_sd = local_trainer.model.state_dict()
        init_prompt_weights = {
            "image_encoder.transformer.ctx_learner.ctx": init_sd["image_encoder.transformer.ctx_learner.ctx"].detach().cpu().clone(),
            "prompt_learner.ctx_learner.ctx": init_sd["prompt_learner.ctx_learner.ctx"].detach().cpu().clone(),
        }
        zero_text_features = local_trainer.get_zero_shot_text_features().detach().cpu()

        selectors_pre = {}
        for c in range(obj_conf.client_num):
            sel = InstanceSelector(label_to_idx=label_to_idx, cfg=obj_conf, device=device)
            monitor_and_accelerate(UL_fed_train_lbs_true[c], train_dataset_fed[c], local_trainer, sel)
            selectors_pre[c] = sel

        train_dataset_fed_use = {}
        result_queue.put((
            "READY",
            worker_idx,
            {
                "gpu_id": str(gpu_id),
                "n_cached": n_cached,
                "init_prompt_weights": init_prompt_weights,
                "zero_text_features": zero_text_features,
            },
        ))

        while True:
            task = task_queue.get()
            if task is None:
                break
            task_id, kind, payload = task

            if kind == "PRE_PSEUDO":
                r = payload["round"]
                c = payload["client"]
                local_trainer.model.load_state_dict(payload["vpt_weight"], strict=False)
                local_trainer.model.load_state_dict(payload["tpt_weight"], strict=False)
                ds_use = copy.deepcopy(train_dataset_fed[c])
                local_proto, data_dist, acc, filepaths, probs, output_logits, initial_features = local_trainer._create_training_dataset_pre(
                    ds_use,
                    copy.deepcopy(ds_use),
                    iter_num=int(r / obj_conf.num_repesudo_round),
                    Selector=selectors_pre[c],
                )
                result_queue.put((
                    "OK",
                    task_id,
                    {
                        "worker_idx": worker_idx,
                        "gpu_id": str(gpu_id),
                        "client": c,
                        "local_prototype": local_proto.detach().cpu(),
                        "data_distribution": data_dist.detach().cpu(),
                        "acc": float(acc),
                        "filepaths": filepaths,
                        "probs": probs.detach().cpu(),
                        "output_logits": output_logits.detach().cpu(),
                        "initial_features": initial_features.detach().cpu(),
                    },
                ))

            elif kind == "SET_SELECTED":
                for c, (fps, lbls) in payload["selected_map"].items():
                    ds = copy.deepcopy(train_dataset_fed[c])
                    ds.update_xy(filepaths=fps, labels=lbls)
                    train_dataset_fed_use[c] = ds
                result_queue.put(("OK", task_id, {"worker_idx": worker_idx, "count": len(payload["selected_map"])}))

            elif kind == "TRAIN_CLIENT":
                t0 = time.time()
                r = payload["round"]
                c = payload["client"]
                print(
                    f"[GPU {gpu_id}] >>> Start Round {r} Client {c} ({len(train_dataset_fed_use[c].filepaths)} imgs)",
                    flush=True,
                )
                if os.environ.get("PARALLEL_CLIENT_SEED", "1") == "1":
                    task_seed = int(obj_conf.OPTIM_SEED) * 10000 + int(r) * 100 + int(c)
                    become_deterministic(task_seed)
                    fedcopl_mod.g.manual_seed(task_seed)

                local_trainer.model.load_state_dict(payload["vpt_weight"], strict=False)
                local_trainer.model.load_state_dict(payload["tpt_weight"], strict=False)
                local_trainer.loss_func = local_trainer.build_loss()
                if os.environ.get("ISOLATE_CLIENT_OPTIM", "1") == "1":
                    local_trainer.optim.state.clear()
                    local_trainer.optim2.state.clear()

                local_trainer.train(
                    train_data=train_dataset_fed_use[c],
                    val_data=None,
                    only_seen=False,
                    round=r,
                    selector=selectors_pre[c],
                )
                sd = local_trainer.model.state_dict()
                result_queue.put((
                    "OK",
                    task_id,
                    {
                        "worker_idx": worker_idx,
                        "gpu_id": str(gpu_id),
                        "client": c,
                        "vpt": sd["image_encoder.transformer.ctx_learner.ctx"].detach().cpu().clone(),
                        "tpt": sd["prompt_learner.ctx_learner.ctx"].detach().cpu().clone(),
                        "elapsed": time.time() - t0,
                    },
                ))

            elif kind == "EVAL_CLIENT":
                c = payload["client"]
                local_trainer.model.load_state_dict(payload["vpt_weight"], strict=False)
                local_trainer.model.load_state_dict(payload["tpt_weight"], strict=False)
                acc = local_trainer.test_predictions(test_dataset_fed[c])
                result_queue.put((
                    "OK",
                    task_id,
                    {
                        "worker_idx": worker_idx,
                        "gpu_id": str(gpu_id),
                        "client": c,
                        "acc": float(acc),
                    },
                ))
            else:
                raise ValueError(f"Unknown task kind: {kind}")

    except Exception as exc:
        result_queue.put(("ERR", worker_idx, f"{exc}\n{traceback.format_exc()}"))


def dispatch_lpt(worker_in_queues, result_queue, jobs, make_task):
    # Dynamic LPT (Longest Processing Time first) scheduler across persistent GPU workers.
    pending = sorted(jobs, key=lambda x: x[0], reverse=True)
    n_workers = len(worker_in_queues)
    in_flight = 0
    results = {}
    next_id = 0

    for w in range(min(n_workers, len(pending))):
        _, job = pending.pop(0)
        kind, payload = make_task(job)
        worker_in_queues[w].put((next_id, kind, payload))
        next_id += 1
        in_flight += 1

    while in_flight > 0:
        status, tid_or_w, data = result_queue.get()
        if status == "ERR":
            raise RuntimeError(f"GPU worker {tid_or_w} failed:\n{data}")
        if status != "OK":
            raise RuntimeError(f"Unexpected worker message status={status!r}")
        w = data["worker_idx"]
        results[data["client"]] = data
        if "elapsed" in data:
            print(
                f"  [GPU {data['gpu_id']}] <<< Done Client {data['client']} in {data['elapsed']:.1f}s ({len(results)}/{len(jobs)})",
                flush=True,
            )
        in_flight -= 1
        if pending:
            _, job = pending.pop(0)
            kind, payload = make_task(job)
            worker_in_queues[w].put((next_id, kind, payload))
            next_id += 1
            in_flight += 1

    return results
