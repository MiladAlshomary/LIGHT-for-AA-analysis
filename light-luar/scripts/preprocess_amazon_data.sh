# Copyright 2023 Lawrence Livermore National Security, LLC and other
# LUAR Project Developers.
#
# SPDX-License-Identifier: Apache-2.0

#! /usr/bin/env bash

# Usage: ./scripts/preprocess_amazon_data.sh <dir with All_Amazon_Review.json.gz> <data_path from file_config.ini>
raw_dir=${1:-/project/6123602/alshomam/code/LIGHT-for-AA-analysis/LIGHT-data/downloads/amazon}
out_dir=${2:-/project/6123602/alshomam/code/LIGHT-for-AA-analysis/LIGHT-data/processed}/raw_amazon

mkdir -p ${out_dir}

data_path="${raw_dir}/All_Amazon_Review.json.gz"
stats_path="${raw_dir}/stats.npy"

python scripts/process_amazon_rawtxt.py ${data_path} ${stats_path} ${out_dir}/out_raw_100.jsonl

head -n 100000 ${out_dir}/out_raw_100.jsonl > ${out_dir}/train.jsonl
tail -n 35059 ${out_dir}/out_raw_100.jsonl > ${out_dir}/validation.jsonl

python scripts/split_amazon.py ${out_dir}
