import argparse
import time

import numpy as np
import torch

from sen2classification.datamodules import seed_worker
from sen2classification.datasets import CLOUD_OR_NODATA, InMemoryTimeSeriesDataset


def build_dataset(args):
    return InMemoryTimeSeriesDataset(
        input_filepath=args.input_file,
        dbname=args.dbname,
        sequence_length=args.sequence_length,
        satellite_input_channels=args.satellite_input_channels,
        quality_mask=args.quality_mask,
        return_mode=args.return_mode,
        time_encoding=args.time_encoding,
        num_workers=args.num_workers,
        where=args.where,
        append_ndvi=args.append_ndvi,
        eliminate_nodata=args.eliminate_nodata,
    )


def benchmark_getitem(dataset, num_items, seed):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(dataset), size=num_items)

    t0 = time.perf_counter()
    for idx in indices:
        dataset[idx]
    dt = time.perf_counter() - t0

    return {
        "count": num_items,
        "seconds": dt,
        "items_per_second": num_items / dt if dt > 0 else float("inf"),
        "milliseconds_per_item": 1000 * dt / num_items if num_items > 0 else 0.0,
    }


def build_dataloader(dataset, batch_size, num_workers, persistent_workers):
    generator = torch.Generator()
    generator.manual_seed(0)

    dataloader_kwargs = {}
    if num_workers > 0:
        dataloader_kwargs["multiprocessing_context"] = "fork"

    return torch.utils.data.DataLoader(
        dataset,
        pin_memory=True,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=persistent_workers and num_workers > 0,
        generator=generator,
        worker_init_fn=seed_worker,
        **dataloader_kwargs,
    )


def benchmark_dataloader(dataset, batch_size, num_workers, num_batches, device, persistent_workers):
    loader = build_dataloader(dataset, batch_size, num_workers, persistent_workers)
    iterator = iter(loader)

    fetch_times = []
    copy_times = []
    batch_sizes = []

    use_cuda_copy = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda_copy:
        torch.cuda.synchronize()

    for _ in range(num_batches):
        t0 = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        fetch_times.append(time.perf_counter() - t0)

        tree_ids, boas, times, mask, classes = batch
        batch_sizes.append(len(tree_ids))

        if use_cuda_copy:
            t0 = time.perf_counter()
            boas = boas.to(device, non_blocking=True)
            times = times.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            classes = classes.to(device, non_blocking=True)
            torch.cuda.synchronize()
            copy_times.append(time.perf_counter() - t0)

    samples = sum(batch_sizes)
    fetch_seconds = sum(fetch_times)
    copy_seconds = sum(copy_times)

    result = {
        "batches": len(fetch_times),
        "samples": samples,
        "fetch_seconds": fetch_seconds,
        "fetch_batches_per_second": len(fetch_times) / fetch_seconds if fetch_seconds > 0 else float("inf"),
        "fetch_samples_per_second": samples / fetch_seconds if fetch_seconds > 0 else float("inf"),
        "fetch_milliseconds_per_batch": 1000 * fetch_seconds / len(fetch_times) if fetch_times else 0.0,
    }

    if copy_times:
        result.update(
            {
                "copy_seconds": copy_seconds,
                "copy_samples_per_second": samples / copy_seconds if copy_seconds > 0 else float("inf"),
                "copy_milliseconds_per_batch": 1000 * copy_seconds / len(copy_times),
            }
        )

    return result


def print_result(title, stats):
    print(title)
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark dataset item access and dataloader throughput.")
    parser.add_argument("input_file")
    parser.add_argument("dbname")
    parser.add_argument("--where", default="")
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--satellite-input-channels", type=int, default=10)
    parser.add_argument("--quality-mask", type=int, default=CLOUD_OR_NODATA)
    parser.add_argument("--return-mode", choices=["random", "single", "double", "last", "all"], default="random")
    parser.add_argument("--time-encoding", choices=["doy", "absolute"], default="doy")
    parser.add_argument("--append-ndvi", action="store_true")
    parser.add_argument("--eliminate-nodata", action="store_true")
    parser.add_argument("--num-items", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-batches", type=int, default=200)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    print("Loading dataset")
    t0 = time.perf_counter()
    dataset = build_dataset(args)
    load_seconds = time.perf_counter() - t0
    print(f"  seconds: {load_seconds:.4f}")
    print(f"  samples: {len(dataset)}")

    getitem_stats = benchmark_getitem(dataset, args.num_items, args.seed)
    print_result("getitem benchmark", getitem_stats)

    dataloader_stats = benchmark_dataloader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_batches=args.num_batches,
        device=args.device,
        persistent_workers=args.persistent_workers,
    )
    print_result("dataloader benchmark", dataloader_stats)


if __name__ == "__main__":
    main()