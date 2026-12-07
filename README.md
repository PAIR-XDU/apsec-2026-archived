# PAIR: Payload-Aware Intervention Recognition

This repository contains the prototype implementation, evaluation scripts, and dataset instructions for the paper:  
**"Detecting and Localizing Business Logic Faults in Microservices: A Payload-Aware Causal Approach"**.

## Dataset

Pre-generated trace datasets and model snapshots are available on the **Releases** page of this repository.  
Download the dataset archive from **Releases** and extract files into the repository root directory:
- `ob_normal_traffic_v2.jsonl`: Normal execution traces
- `ob_fault_X_v2.jsonl`: Fault-injected traces (`X ∈ {a, b, c, d, e}`)
- `pair_models.pkl`: SCM snapshot
- `pair_buckets`: Path buckets snapshot

## Quick Start

### 1. Run PAIR
```bash
python diagnose_streaming.py
```

### 2. Evaluate
```bash
python compare_rca_methods.py
```

### 3. Generate Trace Data (Optional)
If you wish to regenerate the dataset from scratch instead of downloading it from Releases:
1. Start the services:
   ```bash
   docker compose up --build -d
   ```
2. Wait for all services to start, then generate both normal and fault-injected traces (`ob_normal_traffic_v2.jsonl` and `ob_fault_X_v2.jsonl`, where `X ∈ {a, b, c, d, e}`):
   ```bash
   python generate_normal_data_v2.py
   ```
3. Stop the containers when finished:
   ```bash
   docker compose down
   ```

## Contact

For questions or feedback, please contact: zyq4480@qq.com
