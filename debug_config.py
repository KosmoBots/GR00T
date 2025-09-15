#!/usr/bin/env python3

# 调试脚本：检查数据配置和数据集的匹配性

import sys
import os
sys.path.append('/home/lab/wy/Isaac-GR00T')

from gr00t.experiment.data_config import DATA_CONFIG_MAP

def check_config():
    print("Available data configs:")
    for config_name in DATA_CONFIG_MAP.keys():
        print(f"  - {config_name}")

    print("\n" + "="*50)
    print("Checking default config 'fourier_gr1_arms_only':")

    config_cls = DATA_CONFIG_MAP["fourier_gr1_arms_only"]
    print(f"Video keys: {config_cls.video_keys}")
    print(f"State keys: {config_cls.state_keys}")
    print(f"Action keys: {config_cls.action_keys}")

    # 检查数据集的modality信息
    print("\n" + "="*50)
    print("Dataset modality info:")
    import json
    with open('/home/lab/wy/Isaac-GR00T/my_data/robot_sim.PickNPlace/meta/modality.json', 'r') as f:
        modality_data = json.load(f)

    print("Available video keys in dataset:")
    for key in modality_data.get('video', {}):
        print(f"  - {key}")

if __name__ == "__main__":
    check_config()