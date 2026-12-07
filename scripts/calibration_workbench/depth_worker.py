"""Short, supervised Orbbec depth stream used by the local workbench."""

import argparse
from pathlib import Path

from .geometry import write_json
from sfa.orbbec import OrbbecSource


def stage(message):
    print("DEPTH_STAGE " + message, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Gemini 深度流预热分段")
    parser.add_argument("serial")
    parser.add_argument("root", type=Path)
    parser.add_argument("capture_id")
    parser.add_argument("segment", type=int, choices=(1,2))
    parser.add_argument("--extra-ids", nargs="+", default=[])
    args = parser.parse_args()
    if args.extra_ids and (args.segment != 2 or len(args.extra_ids) > 2):
        parser.error("第二段最多可取三组深度。")
    burst_ids = [args.capture_id, *args.extra_ids]
    bursts = []
    stage("连接深度流")
    with OrbbecSource(serial=args.serial) as camera:
        stage("深度预热")
        progress = camera.warm_depth(seconds=10, min_frames=300)
        progress["segment"] = args.segment
        if args.segment == 2 and not args.extra_ids:
            stage("采集 15 帧深度")
            captured = camera.grab(15, warmup=0, acq_id=args.capture_id, note="标定工作台深度采集")
            if captured.depth_stack.shape[0] != 15:
                raise ValueError("没有取齐 15 帧有效深度。")
            stage("写入原始深度数据")
            captured.save(args.root)
        elif args.segment == 2:
            last_device_time = None
            last_host_time = None
            for index, capture_id in enumerate(burst_ids, start=1):
                if index > 1:
                    camera.warm_depth(seconds=1, min_frames=0)
                stage(f"采集第 {index}/{len(burst_ids)} 组 15 帧深度")
                burst = camera.grab(15, warmup=0, acq_id=capture_id, note="整批共用预热试测",
                                    record_host_timing=True)
                host = burst.extra["frame_host_monotonic_ns"]
                device = burst.timestamps_us
                if (burst.depth_stack.shape[0] != 15 or len(host) != 15
                        or any(a >= b for a, b in zip(host, host[1:]))
                        or (last_host_time is not None and host[0] <= last_host_time)):
                    raise ValueError("共用预热试测未取齐时间有序且互不重复的深度帧。")
                last_host_time = host[-1]
                if any(device):
                    if (any(a >= b for a, b in zip(device, device[1:]))
                            or (last_device_time is not None and device[0] <= last_device_time)):
                        raise ValueError("共用预热试测的相机时间戳重复或回退。")
                    last_device_time = device[-1]
                bursts.append(burst)
        stage("关闭深度流")
    for burst in bursts:
        burst.save(args.root)
    write_json(args.root / f"warmup_{args.segment}.json", progress)


if __name__ == "__main__":
    main()
