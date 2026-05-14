import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
UNSW_RAW_DIR = REPO_ROOT / "datasets" / "raw" / "unsw_nb15"
PROCESSED_DIR = REPO_ROOT / "datasets" / "processed" / "spider_unsw"

print("Loading curated training set...")
train_df = pd.read_csv(UNSW_RAW_DIR / "UNSW_NB15_training-set.csv")

# The 49 columns of the raw UNSW-NB15 dataset
raw_cols = [
    'srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 'sbytes', 'dbytes', 
    'sttl', 'dttl', 'sloss', 'dloss', 'service', 'sload', 'dload', 'spkts', 'dpkts', 
    'swin', 'dwin', 'stcpb', 'dtcpb', 'smean', 'dmean', 'trans_depth', 'response_body_len', 
    'sjit', 'djit', 'Stime', 'Ltime', 'sinpkt', 'dinpkt', 'tcprtt', 'synack', 'ackdat', 
    'is_sm_ips_ports', 'ct_state_ttl', 'ct_flw_http_mthd', 'is_ftp_login', 'ct_ftp_cmd', 
    'ct_srv_src', 'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm', 
    'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'attack_cat', 'label'
]

print("Loading raw UNSW-NB15_1.csv...")
raw_df = pd.read_csv(
    UNSW_RAW_DIR / "UNSW-NB15_1.csv",
    header=None, 
    names=raw_cols,
    low_memory=False
)

# 1. Calculate missing 'rate' column: rate = (spkts + dpkts) / dur
print("Calculating missing features...")
# Avoid division by zero
dur_safe = np.where(raw_df['dur'] == 0, 1e-6, raw_df['dur'])
raw_df['rate'] = (raw_df['spkts'] + raw_df['dpkts']) / dur_safe

# 2. Keep only columns that exist in the training set
target_cols = [c for c in train_df.columns if c != 'id'] # Drop 'id' as it's just an index
raw_df = raw_df[target_cols]

# 3. Combine both datasets
print("Combining datasets...")
train_df = train_df.drop(columns=['id'], errors='ignore')
combined_df = pd.concat([train_df, raw_df], ignore_index=True)

# 4. Save to final file
output_path = PROCESSED_DIR / "UNSW_COMBINED.csv"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
print(f"Saving combined dataset to {output_path}...")
combined_df.to_csv(output_path, index=False)

print(f"Done! Final dataset has {len(combined_df)} rows and {len(combined_df.columns)} columns.")
