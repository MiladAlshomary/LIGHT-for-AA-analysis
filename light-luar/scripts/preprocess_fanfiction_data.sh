# Copyright 2023 Lawrence Livermore National Security, LLC and other
# LUAR Project Developers.
#
# SPDX-License-Identifier: Apache-2.0

#! /usr/bin/env bash

# Usage: ./scripts/preprocess_fanfiction_data.sh <pan20 large dir> <data_path from file_config.ini>
raw_dir=${1:-/project/6123602/alshomam/code/LIGHT-for-AA-analysis/LIGHT-data/downloads/pan20/pan20-authorship-verification-training-large}
out_dir=${2:-/project/6123602/alshomam/code/LIGHT-for-AA-analysis/LIGHT-data/processed}/pan_paragraph

mkdir -p ${out_dir}

data_path="${raw_dir}/pan20-authorship-verification-training-large.jsonl"
truth_path="${raw_dir}/pan20-authorship-verification-training-large-truth.jsonl"

python scripts/preprocess_pan_into_paragraphs.py ${data_path} ${truth_path} ${out_dir} --num_workers ${SLURM_CPUS_PER_TASK:-8} "${@:3}"
