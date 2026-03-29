# =========================================================
# COMPLETE SECURE 3-LAYER HFL SYSTEM (FINAL VERSION)
# FedAvg | FedGKD | pFedMe | pFedKD-WCL (Proposed)c
# ECC + RSU + AWS S3 + Full Metrics + Confusion Matrix
# =========================================================

#!pip install boto3 cryptography seaborn -q

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import copy
import io
import time
import boto3
import matplotlib.pyplot as plt
import seaborn as sns

from getpass import getpass
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve
import torch.nn.functional as F
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    log_loss
)

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding as sym_padding
import os
import asyncio
import concurrent.futures
import base64

# =============================
# SETTINGS
# =============================

ROUNDS = 50
LOCAL_EPOCHS = 5
LR = 0.0005
NUM_RSUS = 10
MAX_MALICIOUS_RATIO = 0.05
SEED = 42
#ALPHA, BETA, GAMMA = 1.0, 0.5, 0.8
#ALPHA, BETA, GAMMA = 0.6, 0.3, 0.1
#ALPHA, BETA, GAMMA = 0.5, 0.2, 0.3
#ALPHA, BETA, GAMMA = 0.6, 0.3, 1.5
#ALPHA, BETA, GAMMA = 0.4, 0.2, 0.3
#ALPHA, BETA, GAMMA = 0.5, 0.2, 0.4
ALPHA, BETA, GAMMA = 0.6, 0.2, 0.6


#device = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device("cpu")


RESULT_DIR = "experiment_results"

os.makedirs(RESULT_DIR, exist_ok=True)

ATTACKS = [
    "benign",
    "data_poisoning",
    "sybil",
    "replay",
    "guessing",
    "impersonation",
    "label_flipping",
    "backdoor"
]

COLORS = {
    "pFedKD-WCL": "#FF1E1E",
    "FedAvg": "#4C72B0",
    "FedGKD": "#55A868",
    "pFedMe": "#7F7F7F"
}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# =============================
# AWS CONFIG
# =============================

#AWS_ACCESS_KEY_ID = getpass("AWS Access Key: ")
#AWS_SECRET_ACCESS_KEY = getpass("AWS Secret Key: ")


REGION = "ap-south-1"
BUCKET = "fl-contentserver"

# =============================
# CLOUD LATENCY SETTINGS
# =============================

#CLOUD_DOWNLOAD_LATENCY = (0.05, 0.15)   # seconds
#CLOUD_UPLOAD_LATENCY = (0.05, 0.20)
#CLIENT_UPLOAD_LATENCY = (0.01, 0.05)

torch.backends.mkldnn.enabled = True
CLOUD_UPLOAD_LATENCY = (0,0)
CLOUD_DOWNLOAD_LATENCY = (0,0)
CLIENT_UPLOAD_LATENCY = (0,0)

# =========================================================
# LAYER 1 — TRUSTED AUTHORITY (ECC + ECDH + HKDF)
# =========================================================

class TrustedAuthority:

    def __init__(self):
        self.private_keys = {}
        self.public_keys = {}
        self.session_keys = {}

    def register_vehicle(self, vid):
        private = ec.generate_private_key(ec.SECP256R1(), default_backend())
        public = private.public_key()
        self.private_keys[vid] = private
        self.public_keys[vid] = public
        return public

    def verify(self, vid):
        return vid in self.private_keys

    def generate_session_key(self, vid, rsu_public_key):

        shared_secret = self.private_keys[vid].exchange(
            ec.ECDH(), rsu_public_key
        )

        derived = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b"IoV-Secure-FL",
            backend=default_backend()
        ).derive(shared_secret)

        self.session_keys[vid] = derived
        return derived

TA = TrustedAuthority()

# =========================================================
# LAYER 2 — RSU
# =========================================================

class RSU:

    def __init__(self):
        # ECC keys for authentication
        self.private = ec.generate_private_key(
            ec.SECP256R1(),
            default_backend()
        )
        self.public = self.private.public_key()

        # vehicle reputation table
        self.reputation = {}

        # buffer for collected client updates
        self.collected_updates = []
        self.collected_updates_count = 0
        

    # ---------------------------------------------------
    # Vehicle authentication using Trusted Authority
    # ---------------------------------------------------
    def authenticate(self, vid):

        if not TA.verify(vid):
            return False

        TA.generate_session_key(vid, self.public)
        return True


    # ---------------------------------------------------
    # Update scoring + reputation update
    # ---------------------------------------------------
    def score_update(self, vid, local_params, global_model, algo, X_pub):

        delta = []
        global_vec = []

        for gp, lp in zip(global_model.parameters(), local_params):

            delta.append((lp - gp.data).view(-1))
            global_vec.append(gp.data.view(-1))

        delta = torch.cat(delta)
        global_vec = torch.cat(global_vec)

        # L2 deviation
        l2 = torch.norm(delta)

        # cosine similarity
        cos = torch.nn.functional.cosine_similarity(
            delta,
            global_vec,
            dim=0
        )

        norm_global = torch.norm(global_vec) + 1e-8

        #score = ALPHA * (l2 / norm_global) + BETA * (1 - cos)
        #score = (ALPHA * torch.tanh(l2 / norm_global) + BETA * (1 - cos))
        score = (ALPHA * torch.tanh(2 * l2 / norm_global) +BETA * (1 - cos)**2)

        # knowledge distillation consistency check
        if algo == "pFedKD-WCL":

            with torch.no_grad():

                original = [p.data.clone() for p in global_model.parameters()]

                temp_model = copy.deepcopy(global_model)
                for p, new_p in zip(temp_model.parameters(), local_params):
                    p.data = new_p.clone().float()

                pred_local = torch.log_softmax(temp_model(X_pub),1)
                pred_global = torch.softmax(global_model(X_pub),1)


                #for p, orig in zip(global_model.parameters(), original):
                #    p.data = orig

                #pred_global = torch.softmax(global_model(X_pub),1)

                kl = nn.KLDivLoss(reduction="batchmean")(pred_local, pred_global)

            score += GAMMA * kl

        # reputation update
        LAMBDA_TRUST = 0.8

        prev = self.reputation.get(vid, 0.5)

        score = torch.clamp(score, 0, 10)

        #trust = LAMBDA_TRUST * prev + (1 - LAMBDA_TRUST) * torch.exp(-score)
        #trust = LAMBDA_TRUST * prev + (1 - LAMBDA_TRUST) * torch.exp(-score * 0.7)
        '''round_factor = np.exp(-0.005 * score)

        trust = 0.8 * prev + 0.2 * round_factor'''
        #round_factor = torch.exp(-score).item()
        #trust = 0.7 * prev + 0.3 * round_factor
        #trust = 0.6 * prev + 0.4 * round_factor
        #trust = max(0.05, min(trust, 0.95))
        #trust = 0.4 * prev + 0.6 * torch.exp(-2.5 * score)
        #trust = 0.3 * prev + 0.7 * torch.exp(-3.5 * score)
        trust = 0.6 * prev + 0.4 * torch.exp(-2.0 * score)
        trust = torch.clamp(trust, 0.1, 0.95)

        self.reputation[vid] = trust

        return trust


    # ---------------------------------------------------
    # Collect client update
    # ---------------------------------------------------
    def collect_update(self, vid, params):
        self.collected_updates.append((vid, params))

    # ---------------------------------------------------
    # Aggregate updates inside RSU
    # ---------------------------------------------------
    # ---------------------------------------------------
    # Aggregate updates inside RSU (Trust-weighted)
    # ---------------------------------------------------
    def aggregate_updates(self):

        if len(self.collected_updates) == 0:
            return None

        aggregated = []
        self.collected_updates_count = len(self.collected_updates)
        # split vehicle ids and params
        vids = [v for v, _ in self.collected_updates]
        updates = [p for _, p in self.collected_updates]

        num_clients = len(updates)

        # ----------------------------
        # Get trust scores for vehicles
        # ----------------------------
        trusts = []

        for vid in vids:
            trusts.append(self.reputation.get(vid, 0.5))

        trusts = torch.tensor(trusts, dtype=torch.float32)

        # normalize weights
        trusts = trusts / trusts.sum()
        # ----------------------------
        # Weighted aggregation
        # ----------------------------
        for layer in range(len(updates[0])):

            stacked = torch.stack([
                    #torch.clamp(client[layer].float(), -2, 2)
                    client[layer].float()
                    
                    for client in updates
                ])

            weight_shape = [len(trusts)] + [1]*(stacked.dim()-1)

            weighted = stacked * trusts.view(*weight_shape)

            #aggregated.append(weighted.sum(0))
            median_update = torch.median(stacked, dim=0).values
            mean_update = weighted.sum(0)

            #aggregated.append(0.4 * mean_update + 0.6 * median_update)
            #aggregated.append(0.8 * mean_update + 0.2 * median_update)
            aggregated.append(0.6 * mean_update + 0.4 * median_update)
          

        # clear buffer
        self.collected_updates = []

        return aggregated

    # ---------------------------------------------------
    # Compute average trust of vehicles under this RSU
    # (Used for RSU trust filtering)
    # ---------------------------------------------------
    def get_rsu_trust(self):

        if len(self.reputation) == 0:
            return 0.5

        return np.mean(list(self.reputation.values()))


    # ---------------------------------------------------
    # Reset RSU buffer before next round
    # ---------------------------------------------------
    def reset_buffer(self):

        self.collected_updates = []


# Create RSU network
rsus = [RSU() for _ in range(NUM_RSUS)]


# =========================================================
# LAYER 3 — CONTENT SERVER
# =========================================================


class ContentServer:

    def __init__(self, bucket, region,
                 aws_access_key_id,
                 aws_secret_access_key):

        self.bucket = bucket
        print("\ncontent server initialized")

        self.s3 = boto3.client(
            "s3",
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            region_name=region
        )
        print("\n Connected to S3 bucket:", bucket)

    # -----------------------------
    # Latency Simulation
    # -----------------------------
    def simulate_upload_latency(self):
        time.sleep(random.uniform(*CLOUD_UPLOAD_LATENCY))

    def simulate_download_latency(self):
        time.sleep(random.uniform(*CLOUD_DOWNLOAD_LATENCY))

    # -----------------------------
    # Upload client update
    # -----------------------------
    def upload_update(self, algo, client_id, round_num, params):

        time.sleep(random.uniform(*CLIENT_UPLOAD_LATENCY))

        buffer = io.BytesIO()
        torch.save(params, buffer)
        buffer.seek(0)

        key = f"{algo}/round_{round_num}/client_{client_id}.pt"

        self.simulate_upload_latency()
        print(f"Uploading model to S3: {key}")
        self.s3.upload_fileobj(buffer, self.bucket, key)
        print("\n uploaded")

    # -----------------------------
    # Download all updates
    # -----------------------------
    def download_round_updates(self, algo, round_num):

        prefix = f"{algo}/round_{round_num}/"

        self.simulate_download_latency()

        response = self.s3.list_objects_v2(
            Bucket=self.bucket,
            Prefix=prefix
        )

        updates = []

        if "Contents" not in response:
            return updates

        for obj in response["Contents"]:

            buffer = io.BytesIO()

            self.s3.download_fileobj(
                self.bucket,
                obj["Key"],
                buffer
            )

            buffer.seek(0)
            updates.append(torch.load(buffer, map_location=device))

        return updates

    # -----------------------------
    # Upload global model
    # -----------------------------
    def upload_global_model(self, algo, round_num, model):

        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)

        key = f"{algo}/global_round_{round_num}.pt"

        self.simulate_upload_latency()
        print("Uploading model to cloud...")
        self.s3.upload_fileobj(buffer, self.bucket, key)
        print("Uploaded model to cloud...")

    # -----------------------------
    # Download global model
    # -----------------------------
    def download_global_model(self, algo, round_num, model):

        key = f"{algo}/global_round_{round_num}.pt"

        buffer = io.BytesIO()

        self.simulate_download_latency()
        print("downloading model to cloud...")
 
        self.s3.download_fileobj(self.bucket, key, buffer)
        buffer.seek(0)
        print("downloaded model to cloud...")

        model.load_state_dict(torch.load(buffer, map_location=device))

        return model

content_server = ContentServer(
    BUCKET,
    REGION,
    aws_access_key_id,
    aws_secret_access_key
)

def clear_bucket_prefix(algo):

    response = content_server.s3.list_objects_v2(
        Bucket=BUCKET,
        Prefix=f"{algo}/"
    )

    if "Contents" in response:
        for obj in response["Contents"]:
            content_server.s3.delete_object(
                Bucket=BUCKET,
                Key=obj["Key"]
            )
# =========================================================
# MODEL
# =========================================================
class FLModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(4,128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Linear(128,64),
            nn.ReLU(),

            nn.Linear(64,32),
            nn.ReLU(),

            nn.Linear(32,16),
            nn.ReLU(),

            nn.Linear(16,2)
        )

    def forward(self,x):
        return self.net(x)


# =========================================================
# FOCAL LOSS (Imbalance + Hard Sample Focus)
# =========================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ce = nn.CrossEntropyLoss(weight=alpha, reduction='none')

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)  # Prob of correct class
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# =========================================================
# DATA
# =========================================================

#df = pd.read_csv("/content/drive/MyDrive/vehicle_data.csv")

df = pd.read_csv("vehicle_data.csv")

df["label"] = (
    (df["speed"] > 30) &
    (df["acceleration"].abs() > 1.5) |
    (df["waiting_time"] > 20)
).astype(int)

noise = np.random.rand(len(df)) < 0.05
df.loc[noise,"label"] = 1 - df.loc[noise,"label"]

features = ["speed","acceleration","waiting_time","distance"]
train_df, test_df = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=SEED
)
#train_df, pub_df = train_test_split(train_df, test_size=0.1, random_state=SEED)
train_df, pub_df = train_test_split(
    train_df,
    test_size=0.35,
    random_state=SEED
)
# =============================
# FOCAL LOSS WITH SAFE CLASS WEIGHTS
# =============================
class_counts = train_df["label"].value_counts().to_dict()

# Ensure both classes exist
for cls in [0, 1]:
    if cls not in class_counts:
        class_counts[cls] = 1
total = class_counts[0] + class_counts[1]

weights = torch.tensor(
    [
        total/(2*class_counts[0]),
        total/(2*class_counts[1])
    ],
    dtype=torch.float32
).to(device)

#criterion = FocalLoss(alpha=weights, gamma=1.0)
ce_loss = nn.CrossEntropyLoss()
focal_loss = FocalLoss(alpha=weights, gamma=1.0)


scaler = StandardScaler()
train_df[features]=scaler.fit_transform(train_df[features])
test_df[features]=scaler.transform(test_df[features])
pub_df[features]=scaler.transform(pub_df[features])

clients=[]
for vid,g in train_df.groupby("vehicle_id"):
    TA.register_vehicle(vid)
    clients.append({
        "id":vid,
        "X":torch.tensor(g[features].values,
                         dtype=torch.float32).to(device),
        "y":torch.tensor(g["label"].values,
                         dtype=torch.long).to(device)
    })

NUM_CLIENTS=len(clients)

for idx,c in enumerate(clients):
    c["rsu"]=idx%NUM_RSUS
    rsus[c["rsu"]].authenticate(c["id"])
    rsus[c["rsu"]].reputation[c["id"]] = 0.5   # 🔥 ADD THIS LINE

X_test=torch.tensor(test_df[features].values,
                    dtype=torch.float32).to(device)
y_test=torch.tensor(test_df["label"].values,
                    dtype=torch.long).to(device)

#X_pub=torch.tensor(pub_df[features].values,dtype=torch.float32).to(device)

X_pub = torch.tensor(
    pub_df[features].values.astype(np.float32)
).to(device)

X_train_full=torch.tensor(train_df[features].values,
                          dtype=torch.float32).to(device)
y_train_full=torch.tensor(train_df["label"].values,
                          dtype=torch.long).to(device)
X_pub = X_pub.float()
X_test = X_test.float()
X_train_full = X_train_full.float()

plt.figure(figsize=(6,5))
corr = df[features + ["label"]].corr()

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Matrix")
plt.show()
print("correlation map of dataset displayed.")
# ==========================================================
# SEPARATE LOCAL AND SERVER GFLOPs
# ==========================================================
print("Read all computational functions")
def compute_forward_flops(model):
    """
    Computes single forward pass FLOPs for Linear layers.
    """
    flops = 0
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            flops += 2 * layer.in_features * layer.out_features
    return flops

def compute_local_gflops(model, avg_samples, num_clients, local_epochs, algo):

    base_forward = compute_forward_flops(model)  # P

    # Correct multipliers
    if algo == "FedAvg":
        multiplier = 3  # Forward + Backward

    elif algo == "FedGKD":
        multiplier = 4  # Student + Teacher + Backward

    elif algo == "pFedMe":
        multiplier = 4  # Forward + Backward + Proximal

    elif algo == "pFedKD-WCL":
        multiplier = 6  # Student + Teacher + KL + WCL + Backward

    else:
        multiplier = 3

    total_flops = (
        base_forward *
        multiplier *
        avg_samples *
        local_epochs *
        num_clients *
        ROUNDS
    )

    return total_flops / 1e9  # Convert to GFLOPs

def compute_server_gflops(model, NUM_RSUS, algo):

    total_params = sum(p.numel() for p in model.parameters())

    # Aggregation cost
    agg_cost = total_params * (NUM_RSUS - 1) * ROUNDS

    # KD or filtering overhead
    kd_cost = 0

    if algo == "FedGKD":
        kd_cost = total_params * ROUNDS   # Distillation forward

    elif algo == "pFedKD-WCL":
        kd_cost = 2 * total_params * ROUNDS   # KL + WCL scoring

    total_server = agg_cost + kd_cost

    return total_server / 1e9

# =========================================================
# ATTACK FUNCTION
# =========================================================

def apply_attack(params, attack, global_params, client_data=None):

    if attack == "data_poisoning":
        return [p + torch.randn_like(p)*0.05 for p in params]

    if attack == "sybil":
        return [torch.randn_like(p)*0.2 for p in params]

    if attack == "replay":
        return [p + torch.randn_like(p)*0.01 for p in global_params]

    if attack == "guessing":
        return [p + 0.01*torch.sign(torch.randn_like(p)) for p in params]

    if attack == "impersonation":
        return [p*(-1) for p in params]
    if attack == "backdoor":
        return params

    return params



# =========================================================
# ENCRYPTION UTILITIES (AES-CBC)
# =========================================================
print("\n Read encryption and decryption functions")
def encrypt_params(params, key):
    iv = os.urandom(16)

    cipher = Cipher(
        algorithms.AES(key),
        modes.CBC(iv),
        backend=default_backend()
    )
    encryptor = cipher.encryptor()

    padder = sym_padding.PKCS7(128).padder()

    flat = torch.cat([p.view(-1) for p in params]).cpu().numpy().tobytes()
    padded = padder.update(flat) + padder.finalize()

    ciphertext = encryptor.update(padded) + encryptor.finalize()

    return iv, ciphertext

def decrypt_params(iv, ciphertext, key, template_params):

    cipher = Cipher(
        algorithms.AES(key),
        modes.CBC(iv),
        backend=default_backend()
    )
    decryptor = cipher.decryptor()

    padded = decryptor.update(ciphertext) + decryptor.finalize()

    unpadder = sym_padding.PKCS7(128).unpadder()
    data = unpadder.update(padded) + unpadder.finalize()

    flat = np.frombuffer(data, dtype=np.float32)

    new_params = []
    idx = 0
    for p in template_params:
        size = p.numel()
        new = torch.tensor(flat[idx:idx+size],dtype=torch.float32).view(p.shape).to(device)
        #new = torch.tensor(flat[idx:idx+size]).view(p.shape).to(device)
        new_params.append(new)
        idx += size

    return new_params

# =========================================================
# BACKDOOR SUCCESS RATE
# =========================================================
print("Read backdoor success rate function")
def compute_backdoor_success_rate(model, X_test, y_test, target_class=1):

    model.eval()
    with torch.no_grad():

        # Select only NON-target clean samples
        mask = (y_test != target_class)

        X_clean = X_test[mask]
        y_clean = y_test[mask]

        # Inject trigger ONLY into selected samples
        trigger = torch.zeros_like(X_clean)
        #trigger[:, 0] = 5.0
        #trigger[:,0] = 10.0 #data is standardized so, this is extremely large.
        trigger[:,0] = 2.0

        X_triggered = X_clean + trigger

        probs_triggered = torch.softmax(model(X_triggered),1)[:,1]
        preds_triggered = (probs_triggered >= 0.5).long()



        asr = (preds_triggered == target_class).float().mean().item()

        # Optional: clean accuracy on same subset
        probs_clean = torch.softmax(model(X_clean),1)[:,1]
        preds_clean = (probs_clean >= 0.5).long()
        clean_acc_subset = (preds_clean == y_clean).float().mean().item()

    return asr, clean_acc_subset

# ==========================================================
# COMMUNICATION COST (UPLOAD vs DOWNLOAD)
# ==========================================================

def compute_communication_cost(model, NUM_RSUS, num_rounds, precision_bytes=4):
    """
    Computes upload and download cost in MB
    precision_bytes = 4 for float32
    """

    total_params = sum(p.numel() for p in model.parameters())

    # -------- Per Round --------
    upload_per_round = total_params * precision_bytes * NUM_RSUS
    download_per_round = total_params * precision_bytes * NUM_RSUS

    # -------- Across All Rounds --------
    total_upload = upload_per_round * num_rounds
    total_download = download_per_round * num_rounds

    # Convert to MB
    upload_mb = total_upload / (1024 ** 2)
    download_mb = total_download / (1024 ** 2)
    total_mb = (total_upload + total_download) / (1024 ** 2)

    return upload_mb, download_mb, total_mb
# ==========================================================
# FULL REALISTIC SYSTEM COST MODEL
# ==========================================================
print("read full system cost function")
def compute_full_system_cost(
    model,
    num_clients,
    num_rounds,
    local_gflops,
    server_gflops,
    precision_bytes=4,
    compression_ratio=1.0,
    sparsity_ratio=1.0,
    use_logits=False,
    logits_size=0,
    secure_aggregation=False
):
    """
    Computes full system cost including advanced optimizations.
    """

    total_params = sum(p.numel() for p in model.parameters())

    # -------- Communication Size Per Client --------
    if use_logits:
        # Send logits instead of model
        upload_size = logits_size * precision_bytes
        download_size = total_params * precision_bytes
    else:
        effective_params = total_params * compression_ratio * sparsity_ratio
        upload_size = effective_params * precision_bytes
        download_size = effective_params * precision_bytes

    # Secure aggregation doubles upload
    if secure_aggregation:
        upload_size *= 2

    # -------- Total Communication --------
    total_upload = upload_size * num_clients * num_rounds
    total_download = download_size * num_clients * num_rounds

    upload_mb = total_upload / (1024 ** 2)
    download_mb = total_download / (1024 ** 2)
    total_comm_mb = (total_upload + total_download) / (1024 ** 2)

    # -------- Additional Secure Aggregation Compute --------
    if secure_aggregation:
      secure_server_overhead = (2 * total_params * num_clients * num_rounds) / 1e9
    else:
      secure_server_overhead = 0

    total_server_gflops = server_gflops + secure_server_overhead
    total_system_gflops = local_gflops + total_server_gflops

    return {
        "Local GFLOPs": local_gflops,
        "Server GFLOPs": total_server_gflops,
        "Upload (MB)": upload_mb,
        "Download (MB)": download_mb,
        "Total Communication (MB)": total_comm_mb,
        "Total System GFLOPs": total_system_gflops
    }
print("completed reading all functions")

# =========================================================
# TRAINING
# =========================================================

# =========================================================
# REALISTIC CLOUD-ORCHESTRATED SECURE HFL TRAINING
# =========================================================
torch.set_num_threads(os.cpu_count())
print("Read the run algorithm function")


def run_algorithm(algo):
    print("started run_algorithm")

    model = FLModel().to(device)

    global_train, global_test = [], []
    local_train, local_test = [], []
    global_train_acc, global_test_acc = [], []
    local_train_acc, local_test_acc = [], []
    rsu_trust_history = []

    attack_detected = 0
    attack_total = 0 
    detection = 0
    total_attacks = 0
    convergence_round = None

    # --------------------------------------------------
    # INITIAL CLOUD SYNC
    # --------------------------------------------------
    print("trying to sync to cloud to upload")
    content_server.upload_global_model(algo, 0, model)
    print("sync to cloud(uploaded global)")

    for r in range(ROUNDS):
        print(f"\n communication round started for {algo}")
        for rsu in rsus:
            rsu.reset_buffer()

        print(f"\n{algo} ===== Round {r} =====", flush=True)

        # --------------------------------------------------
        # CLOUD → GLOBAL SERVER
        # --------------------------------------------------
        print("trying to download the global model from the cloud")
        model = content_server.download_global_model(algo, r, model)
        print("downloded")
        for p in model.parameters():
            p.data = p.data.float()
        global_params = [p.detach().clone() for p in model.parameters()]

        malicious = random.sample(
            range(NUM_CLIENTS),
            random.randint(0, int(NUM_CLIENTS * MAX_MALICIOUS_RATIO))
        )

        # --------------------------------------------------
        # CLIENT LOCAL TRAINING (ASYNC UPLOAD)
        # --------------------------------------------------
        import threading
        attack_lock = threading.Lock()
        def client_process(i, client):

            attack = "benign"
            nonlocal total_attacks, attack_total

            if i in malicious:
                attack = random.choice(ATTACKS[1:])
                with attack_lock:
                    total_attacks += 1
                    #attack_total += 1

            #local_model = copy.deepcopy(model)
            local_model = FLModel().to(device)
            local_model.load_state_dict(model.state_dict())
            opt = optim.Adam(local_model.parameters(), lr = LR * (0.995 ** r))

            if algo == "pFedMe":
                mu = 0.01

            for _ in range(LOCAL_EPOCHS):

                opt.zero_grad()
                local_X = client["X"].clone()
                local_y = client["y"].clone()

                if attack == "label_flipping":
                    local_y = 1 - local_y

                if attack == "backdoor":
                    trigger = torch.zeros_like(local_X)
                    trigger[:,0] = 2.0
                    local_X = local_X + trigger
                    local_y = torch.ones_like(local_y)

                out = local_model(local_X)
                #loss = criterion(out, local_y)
                # Algorithm-specific loss
                if algo == "pFedKD-WCL":
                    loss = focal_loss(out, local_y)
                else:
                    loss = ce_loss(out, local_y)

                if algo == "pFedMe":
                    prox = 0
                    for lp, gp in zip(local_model.parameters(), global_params):
                        prox += torch.norm(lp - gp) ** 2
                    loss += (mu / 2) * prox

                loss.backward()
                
                # Disable clipping for FedGKD (important)
                if algo != "FedGKD":
                    torch.nn.utils.clip_grad_norm_(local_model.parameters(), 5)
                opt.step()

            params = [p.detach().clone() for p in local_model.parameters()]
            params = apply_attack(params, attack, global_params)

            # Encryption → RSU scoring
            session_key = TA.session_keys[client["id"]]
            iv, encrypted = encrypt_params(params, session_key)
            decrypted = decrypt_params(iv, encrypted, session_key, global_params)

            ''' score = rsus[client["rsu"]].score_update(
                client["id"], decrypted, model, algo, X_pub
            )'''
            if algo == "pFedKD-WCL":
                score = rsus[client["rsu"]].score_update(
                    client["id"], decrypted, model, algo, X_pub
                )
            else:
                score = 0
            # -----------------------------
            # CLIENT-LEVEL ATTACK DETECTION
            # -----------------------------
            #DETECTION_THRESHOLD = 0.35  # tune this
            DETECTION_THRESHOLD = 0.6

            #trust = rsus[client["rsu"]].reputation[client["id"]]
            trust = rsus[client["rsu"]].reputation.get(client["id"], 0.5)

            is_detected_attack = False

            if algo == "pFedKD-WCL":
                if trust < DETECTION_THRESHOLD:
                    is_detected_attack = True
            # Upload to Cloud
            #content_server.upload_update(algo, client["id"], r, decrypted)
            rsu_id = client["rsu"]
            #rsus[rsu_id].collect_update(decrypted)
            rsus[rsu_id].collect_update(client["id"], decrypted)

            #return score, attack, local_model
            return score, attack, local_model, (attack != "benign"), is_detected_attack

        # Run clients asynchronously
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = [
                executor.submit(client_process, i, client)
                for i, client in enumerate(clients)
            ]
            results_clients = [f.result() for f in futures]

            '''scores = []
            attacks = []
            client_models = []

            for score, attack, model_local in results_clients:
                scores.append(score)
                attacks.append(attack)
                client_models.append(model_local)'''

            scores, attacks, client_models, attack_flags, detected_flags = [], [], [], [], []

            for score, attack, model_local, is_attack, is_detected in results_clients:
                scores.append(score)
                attacks.append(attack)
                client_models.append(model_local)
                attack_flags.append(is_attack)
                detected_flags.append(is_detected)
            # -----------------------------
            # TRUE DETECTION METRIC (CLIENT-LEVEL)
            # -----------------------------
            for is_attack, is_detected in zip(attack_flags, detected_flags):
                if is_attack:
                    attack_total += 1
                    if is_detected:
                        attack_detected += 1

        # --------------------------------------------------
        # SERVER DOWNLOADS ALL UPDATES
        # --------------------------------------------------
        #updates = content_server.download_round_updates(algo, r)
        updates = []
        rsu_ids = []
        updates = []
        rsu_ids = []

        if algo == "pFedKD-WCL":
            # USE RSU SYSTEM
            for rsu_id, rsu in enumerate(rsus):
                agg = rsu.aggregate_updates()
                if agg is not None:
                    updates.append(agg)
                    rsu_ids.append(rsu_id)

        else:
            # 🔥 PURE FedAvg / FedGKD / pFedMe
            updates = []

            for _, _, local_model, _, _ in results_clients:
                params = [p.detach().clone() for p in local_model.parameters()]
                updates.append(params)

        '''for rsu_id, rsu in enumerate(rsus):

            agg = rsu.aggregate_updates()

            if agg is not None:

                updates.append(agg)
                rsu_ids.append(rsu_id)'''

            # Upload aggregated RSU model to cloud
        '''content_server.upload_update(
                    algo,
                    f"RSU_{rsu_id}",
                    r,
                    agg
                )'''

        # --------------------------------------------------
        # RSU FILTERING (Proposed Only)
        # --------------------------------------------------
        if algo == "pFedKD-WCL":

            #TRUST_THRESHOLD = 0.40 if r < 10 else 0.50
            #TRUST_THRESHOLD = 0.55 if r < 10 else 0.65
            #TRUST_THRESHOLD = 0.30 if r < 10 else 0.40
            #TRUST_THRESHOLD = 0.55 if r < 10 else 0.65
            #TRUST_THRESHOLD = 0.45 if r < 10 else 0.60
            #TRUST_THRESHOLD = 0.5 if r < 20 else 0.65
            TRUST_THRESHOLD = 0.35 if r < 30 else 0.5

            rsu_attack_flags = {}

            # before loop, map client → rsu
            for i, client in enumerate(clients):
                rsu_attack_flags.setdefault(client["rsu"], []).append(attack_flags[i])
            filtered = []
            trust_weights = []
            # RSU filtering
            for rsu_id, upd in zip(rsu_ids, updates):

                rsu = rsus[rsu_id]
                trust = np.mean(list(rsu.reputation.values())) if rsu.reputation else 0.5

                if trust > TRUST_THRESHOLD:
                    filtered.append(upd)
                    trust_weights.append(trust)
                #else:
                    # count only attacks from THIS RSU
                    #attack_detected += sum(rsu_attack_flags.get(rsu_id, []))

            ''' for rsu_id, upd in zip(rsu_ids, updates):

                rsu = rsus[rsu_id]

                if len(rsu.reputation) > 0:
                    trust = np.mean(list(rsu.reputation.values()))
                else:
                    trust = 0.5

                if trust > TRUST_THRESHOLD:
                    filtered.append(upd)
                    trust_weights.append(trust)
                if trust < TRUST_THRESHOLD:

                    detected_clients = rsu.collected_updates_count

                    attack_detected += detected_clients'''

            if len(filtered) == 0:
                filtered = updates
                trust_weights = [1.0] * len(updates)

            updates = filtered


        if len(updates) == 0:
            continue

        # --------------------------------------------------
        # GLOBAL AGGREGATION
        # --------------------------------------------------

        new_params = []

        # Default equal weights for normal FL algorithms
        if algo != "pFedKD-WCL":
            trust_weights = torch.ones(len(updates)).to(device)

        else:
            trust_weights = torch.tensor(trust_weights).to(device)

        # Normalize weights
        #trust_weights = trust_weights / trust_weights.sum()
        if trust_weights.sum() == 0:
            trust_weights = torch.ones_like(trust_weights) / len(trust_weights)
        else:
            trust_weights = trust_weights / trust_weights.sum()
            #trust_weights = torch.softmax(trust_weights, dim=0)

        '''for params in zip(*updates):

            #stacked = torch.stack(params)
            stacked = torch.stack([p.float() for p in params])

            weight_shape = [len(trust_weights)] + [1]*(stacked.dim()-1)

            weighted = stacked * trust_weights.view(*weight_shape)

            #new_params.append(weighted.sum(0))
            median = torch.median(stacked, dim=0).values
            mean = weighted.sum(0)

            #new_params.append(0.3 * mean + 0.7 * median)
            new_params.append(0.6 * mean + 0.4 * median)'''
        for params in zip(*updates):

            stacked = torch.stack([p.float() for p in params])

            # 🔥 PURE FedAvg
            if algo == "FedAvg":
                new_params.append(torch.mean(stacked, dim=0))

            # 🔥 FedGKD & pFedMe (NO median, only mean)
            elif algo in ["FedGKD", "pFedMe"]:
                new_params.append(torch.mean(stacked, dim=0))

            # 🔥 YOUR PROPOSED METHOD ONLY
            elif algo == "pFedKD-WCL":

                weight_shape = [len(trust_weights)] + [1]*(stacked.dim()-1)
                weighted = stacked * trust_weights.view(*weight_shape)

                median = torch.median(stacked, dim=0).values
                mean = weighted.sum(0)

                #new_params.append(0.8 * mean + 0.2 * median)
                new_params.append(0.6 * mean + 0.4 * median)
        # Knowledge Distillation for FedGKD and pFedKD-WCL
        if algo == "FedGKD":

            teacher = copy.deepcopy(model)
            teacher.eval()

            student = FLModel().to(device)
            student.load_state_dict(model.state_dict())

            #opt = optim.Adam(student.parameters(), lr=0.002)
            opt = optim.Adam(student.parameters(), lr=0.0002)
            KD_TEMP = 4

            for _ in range(5):
                opt.zero_grad()

                s_out = student(X_pub)
                t_out = teacher(X_pub)

                kd_loss = nn.KLDivLoss(reduction="batchmean")(
                    F.log_softmax(s_out / KD_TEMP, dim=1),
                    F.softmax(t_out / KD_TEMP, dim=1)
                ) * (KD_TEMP ** 2)

                kd_loss.backward()
                opt.step()

            #new_params = [p.detach().clone() for p in student.parameters()]
            # Blend KD with aggregation (VERY IMPORTANT)
            '''for p, kd_p in zip(model.parameters(), student.parameters()):
                #p.data = 0.7 * p.data + 0.3 * kd_p.data
                p.data = 0.95 * p.data + 0.05 * kd_p.data'''
            if algo == "FedGKD" and r < 5:
                for p, kd_p in zip(model.parameters(), student.parameters()):
                    p.data = 0.95 * p.data + 0.05 * kd_p.data
        elif algo == "pFedKD-WCL":

            teacher = FLModel().to(device)

            for p, new in zip(teacher.parameters(), new_params):
                p.data = new.clone().float()

            teacher.eval()

            student = FLModel().to(device)

            for p, new in zip(student.parameters(), new_params):
                p.data = new.clone().float()
            #student = copy.deepcopy(model).to(device)
            #upd = [torch.clamp(p, -2, 2) for p in upd]
            new_params = [torch.clamp(p, -2, 2) for p in new_params]
            for p, new in zip(model.parameters(), new_params):
                p.data = new.clone().float()


            opt = optim.Adam(student.parameters(), lr=0.0003)

            KD_TEMP = 3
            

            for _ in range(5):

                opt.zero_grad()

                #s_out = student(X_pub)
                #t_out = teacher(X_pub)
                #s_out = student(X_pub.float())
                #t_out = teacher(X_pub.float())
                s_out = student(X_pub.float()).float()
                t_out = teacher(X_pub.float()).float()

                teacher_probs = torch.softmax(t_out,1)
                confidence = torch.max(teacher_probs,1)[0].detach()

                kd_loss = (
                    nn.KLDivLoss(reduction="none")(
                        F.log_softmax(s_out/KD_TEMP,1),
                        F.softmax(t_out/KD_TEMP,1)
                    ).sum(1)
                )

                kd_loss = (kd_loss * confidence).mean() * (KD_TEMP**2)

                kd_loss.backward()
                opt.step()

            new_params = [p.detach().clone() for p in student.parameters()]

        for p, new in zip(model.parameters(), new_params):
            p.data = new.clone().float()

        # --------------------------------------------------
        # GLOBAL → CLOUD
        # --------------------------------------------------
        content_server.upload_global_model(algo, r+1, model)

        # --------------------------------------------------
        # GLOBAL METRICS
        # --------------------------------------------------
        # --------------------------------------------------
        # GLOBAL + LOCAL METRICS
        # --------------------------------------------------
        with torch.no_grad():
          # -------- Global metrics --------
          train_out = model(X_train_full)
          test_out = model(X_test)

          gtrain = focal_loss(train_out, y_train_full).item()
          gtest = focal_loss(test_out, y_test).item()

          train_pred = (torch.softmax(train_out,1)[:,1] >= 0.5).long()
          test_pred = (torch.softmax(test_out,1)[:,1] >= 0.5).long()

          gtrain_acc = (train_pred == y_train_full).float().mean().item()
          gtest_acc = (test_pred == y_test).float().mean().item()

          # -------- Local metrics (REALISTIC) --------
          # -------- Local metrics (REALISTIC) --------

          client_train_losses = []
          client_test_losses = []
          client_train_accs = []
          client_test_accs = []

          for lm, client in zip(client_models, clients):

              lm.eval()

              with torch.no_grad():

                  # Train data performance
                  out_train = lm(client["X"])
                  ltrain = focal_loss(out_train, client["y"]).item()

                  pred_train = torch.argmax(out_train, dim=1)
                  ltrain_acc = (pred_train == client["y"]).float().mean().item()

                  # Global test performance
                  out_test = lm(X_test)
                  ltest = focal_loss(out_test, y_test).item()

                  pred_test = torch.argmax(out_test, dim=1)
                  ltest_acc = (pred_test == y_test).float().mean().item()

              client_train_losses.append(ltrain)
              client_test_losses.append(ltest)
              client_train_accs.append(ltrain_acc)
              client_test_accs.append(ltest_acc)

          local_train.append(np.mean(client_train_losses))
          local_test.append(np.mean(client_test_losses))
          local_train_acc.append(np.mean(client_train_accs))
          local_test_acc.append(np.mean(client_test_accs))

          global_train.append(gtrain)
          global_test.append(gtest)
          global_train_acc.append(gtrain_acc)
          global_test_acc.append(gtest_acc)
          rsu_trust_values = []
          for rsu in rsus:
            rsu_trust_values.append(rsu.get_rsu_trust())

          rsu_trust_history.append(np.mean(rsu_trust_values))

        print(f"{algo} Round {r} | " f"Train Acc: {gtrain_acc:.4f} | " f"Test Acc: {gtest_acc:.4f}")


        
    # ======================================================
    # CONFUSION MATRIX + COSTS
    # ======================================================

    with torch.no_grad():
        logits = model(X_test)
        probs = torch.softmax(logits,1)[:,1].cpu().numpy()

    y_true = y_test.cpu().numpy()

    fpr, tpr, thresholds = roc_curve(y_true, probs)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    preds = (probs >= optimal_threshold).astype(int)

    cm = confusion_matrix(y_true, preds)

    avg_samples = np.mean([len(c["y"]) for c in clients])

    local_gflops = compute_local_gflops(
        model, avg_samples, NUM_CLIENTS, LOCAL_EPOCHS, algo
    )

    server_gflops = compute_server_gflops(model, NUM_RSUS, algo)

    upload_mb, download_mb, total_mb = compute_communication_cost(
    model,
    NUM_RSUS,
    ROUNDS,
    precision_bytes=4   # Match system modeling
    )

    backdoor_asr, clean_subset_acc = compute_backdoor_success_rate(
        model, X_test, y_test
    )
    global_final = global_test_acc[-1]
    local_final = local_test_acc[-1]

    #attack_impact = abs(global_final - local_final)
    #attack_impact = abs(clean_acc - final_acc)
    # Attack resistance metric
    #clean_acc = global_test_acc[0]
    #clean_acc = max(global_test_acc[:3])
    #final_acc = global_test_acc[-1]

    #attack_resistance = final_acc / (clean_acc + 1e-8)
    # ===============================
    # CORRECT ATTACK METRICS
    # ===============================

    global_final = global_test_acc[-1]
    local_final = local_test_acc[-1]

    # Attack impact = filtering strength (NOT damage)
    attack_impact = abs(global_final - local_final)

    # Attack resistance = FINAL GLOBAL ACCURACY
    attack_resistance = global_final

    return {
    "conf_matrix": cm,
    "local_gflops": local_gflops,
    "server_gflops": server_gflops,
    "upload_MB": upload_mb,
    "download_MB": download_mb,
    "total_comm_MB": total_mb,
    "backdoor_asr": backdoor_asr,
    "clean_subset_acc": clean_subset_acc,
    "final_model": model,

    # LOSSES
    "global_train_loss": global_train,
    "global_test_loss": global_test,
    "local_train_loss": local_train,
    "local_test_loss": local_test,

    # ACCURACY
    "global_train_acc": global_train_acc,
    "global_test_acc": global_test_acc,
    "local_train_acc": local_train_acc,
    "local_test_acc": local_test_acc,
    "total_attacks": total_attacks,
    "detection_rate": attack_detected / (attack_total + 1e-8),
    "attack_total": attack_total,
    "attack_detected": attack_detected,
    "rsu_trust_history": rsu_trust_history,
    "attack_resistance": attack_resistance,
    "attack_impact": attack_impact
    }




# =========================================================
# RUN ALL
# =========================================================

"""
results={}
for algo in ["FedAvg","FedGKD","pFedMe","pFedKD-WCL"]:
    clear_bucket_prefix(algo)
    # Reset RSU reputation for fair comparison
    for r in rsus:
        r.reputation.clear()

    results[algo]=run_algorithm(algo)"""
print("\n ready to run main loop")
if __name__ == "__main__":

    results = {}

    for algo in ["pFedKD-WCL","FedGKD","FedAvg","pFedMe"]:

        clear_bucket_prefix(algo)
        print(f"\n Started running each algorithm {algo} in main loop")
        for r in rsus:
            print(f"\n rsus started clearing {r}")
            r.reputation.clear()
            r.reset_buffer()
        print("ALL RSU'S ARE EXECUTED")

        results[algo] = run_algorithm(algo)
        print("results of each algorithm stored in the results list")

    print("Training completed.")

full_metrics = []   
algorithms = ["pFedKD-WCL","FedAvg","FedGKD","pFedMe"]
roc_data = {}
sns.set_style("whitegrid")
for algo in algorithms:

    model = results[algo]["final_model"]

    with torch.no_grad():
        logits = model(X_test)
        probs = torch.softmax(logits,1)[:,1].cpu().numpy()

    y_true = y_test.cpu().numpy()
    preds = (probs >= 0.5).astype(int)

    precision = precision_score(y_true, preds)
    recall = recall_score(y_true, preds)
    f1 = f1_score(y_true, preds)
    acc = accuracy_score(y_true, preds)
    auc = roc_auc_score(y_true, probs)

    roc_data[algo] = roc_curve(y_true, probs)

    full_metrics.append({

        "Algorithm": algo,

        "Train Accuracy (Global)": results[algo]["global_train_acc"][-1],
        "Test Accuracy (Global)": results[algo]["global_test_acc"][-1],

        "Train Accuracy (Local)": results[algo]["local_train_acc"][-1],
        "Test Accuracy (Local)": results[algo]["local_test_acc"][-1],

        "Train Loss (Global)": results[algo]["global_train_loss"][-1],
        "Test Loss (Global)": results[algo]["global_test_loss"][-1],

        "Train Loss (Local)": results[algo]["local_train_loss"][-1],
        "Test Loss (Local)": results[algo]["local_test_loss"][-1],

        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc,

        "Upload_MB": results[algo]["upload_MB"],
        "Download_MB": results[algo]["download_MB"],
        "Total_Comm_MB": results[algo]["total_comm_MB"],

        "Local_GFLOPS": results[algo]["local_gflops"],
        "Server_GFLOPS": results[algo]["server_gflops"]

    })

metrics_df = pd.DataFrame(full_metrics)

metrics_path = os.path.join(RESULT_DIR,"complete_metrics_table.csv")
metrics_df.to_csv(metrics_path,index=False)


def save_plot(fig, name):
    path = os.path.join(RESULT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return path


def img_to_html(path):
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    return f'<img src="data:image/png;base64,{encoded}" width="700">'

print("\nSaving all experiment results...")

html_sections = []

algorithms = ["pFedKD-WCL","FedAvg","FedGKD","pFedMe"]


# =========================================================
# COMMUNICATION COST
# =========================================================

fig = plt.figure(figsize=(8,5))

for algo in algorithms:
    plt.bar(
        algo,
        results[algo]["total_comm_MB"],
        color=COLORS[algo]
    )

plt.title("Total Communication Cost (MB)")
plt.ylabel("MB")
plt.xlabel("Algorithm")

path = save_plot(fig,"communication_cost.png")

html_sections.append("<h2>Communication Cost</h2>")
html_sections.append(img_to_html(path))

# =========================================================
# COMPUTATION COST
# =========================================================

fig = plt.figure(figsize=(8,5))

local_vals = [results[a]["local_gflops"] for a in algorithms]
server_vals = [results[a]["server_gflops"] for a in algorithms]

x = np.arange(len(algorithms))

plt.bar(
    x-0.2,
    local_vals,
    width=0.4,
    label="Local GFLOPs",
    color=[COLORS[a] for a in algorithms]
)

plt.bar(
    x+0.2,
    server_vals,
    width=0.4,
    label="Server GFLOPs",
    color=[COLORS[a] for a in algorithms],
    alpha=0.4
)

plt.xticks(x, algorithms)
plt.ylabel("GFLOPs")
plt.title("Computation Cost")

plt.legend()

path = save_plot(fig,"computation_cost.png")

html_sections.append("<h2>Computation Cost</h2>")
html_sections.append(img_to_html(path))
# =========================================================
# CONFUSION MATRICES
# =========================================================

for algo in algorithms:

    cm = results[algo]["conf_matrix"]

    fig = plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred 0","Pred 1"],
        yticklabels=["True 0","True 1"]
    )

    plt.title(f"{algo} Confusion Matrix")

    path = save_plot(fig, f"{algo}_confusion_matrix.png")

    html_sections.append(f"<h2>{algo} Confusion Matrix</h2>")
    html_sections.append(img_to_html(path))


# =========================================================
# GLOBAL LOSS
# =========================================================

fig = plt.figure(figsize=(8,5))

for algo in algorithms:

    plt.plot(
        results[algo]["global_train_loss"],
        label=f"{algo} Train",
        color=COLORS[algo]
    )

    plt.plot(
        results[algo]["global_test_loss"],
        linestyle="--",
        label=f"{algo} Test",
        color=COLORS[algo]
    )

plt.title("Global Train vs Test Loss")
plt.xlabel("Rounds")
plt.ylabel("Loss")
plt.legend()

path = save_plot(fig, "global_loss.png")

html_sections.append("<h2>Global Loss</h2>")
html_sections.append(img_to_html(path))


# =========================================================
# LOCAL LOSS
# =========================================================

fig = plt.figure(figsize=(8,5))

for algo in algorithms:

    plt.plot(
        results[algo]["local_train_loss"],
        label=f"{algo} Train",
        color=COLORS[algo]
    )

    plt.plot(
        results[algo]["local_test_loss"],
        linestyle="--",
        label=f"{algo} Test",
        color=COLORS[algo]
    )

plt.title("Local Train vs Test Loss")
plt.xlabel("Rounds")
plt.ylabel("Loss")
plt.legend()

path = save_plot(fig, "local_loss.png")

html_sections.append("<h2>Local Loss</h2>")
html_sections.append(img_to_html(path))


# =========================================================
# GLOBAL ACCURACY
# =========================================================

fig = plt.figure(figsize=(8,5))

for algo in algorithms:

    plt.plot(
        results[algo]["global_train_acc"],
        label=f"{algo} Train",
        color=COLORS[algo]
    )

    plt.plot(
        results[algo]["global_test_acc"],
        linestyle="--",
        label=f"{algo} Test",
        color=COLORS[algo]
    )

plt.title("Global Train vs Test Accuracy")
plt.xlabel("Rounds")
plt.ylabel("Accuracy")
plt.legend()

path = save_plot(fig, "global_accuracy.png")

html_sections.append("<h2>Global Accuracy</h2>")
html_sections.append(img_to_html(path))


# =========================================================
# LOCAL ACCURACY
# =========================================================

fig = plt.figure(figsize=(8,5))

for algo in algorithms:

    plt.plot(
        results[algo]["local_train_acc"],
        label=f"{algo} Train",
        color=COLORS[algo]
    )

    plt.plot(
        results[algo]["local_test_acc"],
        linestyle="--",
        label=f"{algo} Test",
        color=COLORS[algo]
    )

plt.title("Local Train vs Test Accuracy")
plt.xlabel("Rounds")
plt.ylabel("Accuracy")
plt.legend()

path = save_plot(fig, "local_accuracy.png")

html_sections.append("<h2>Local Accuracy</h2>")
html_sections.append(img_to_html(path))


# =========================================================
# METRICS TABLE
# =========================================================

data = []

for algo in results:

    cm = results[algo]["conf_matrix"]

    TN, FP, FN, TP = cm.ravel()

    accuracy = (TP + TN) / (TP + TN + FP + FN)

    data.append({
        "Algorithm": algo,
        "Accuracy": accuracy,
        "Upload_MB": results[algo]["upload_MB"],
        "Download_MB": results[algo]["download_MB"],
        "Total_Comm_MB": results[algo]["total_comm_MB"],
        "Local_GFLOPS": results[algo]["local_gflops"],
        "Server_GFLOPS": results[algo]["server_gflops"],
        "Backdoor_ASR": results[algo]["backdoor_asr"],
        "Clean_Accuracy": results[algo]["clean_subset_acc"]
    })

metrics_df = pd.DataFrame(data)

metrics_csv = os.path.join(RESULT_DIR, "metrics.csv")
metrics_df.to_csv(metrics_csv, index=False)

html_sections.append("<h2>Metrics Table</h2>")
html_sections.append(metrics_df.to_html(index=False))


# =========================================================
# CORRELATION MATRIX
# =========================================================

corr = metrics_df.drop(columns=["Algorithm"]).corr()

fig = plt.figure(figsize=(8,6))

sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Correlation Matrix")

path = save_plot(fig, "correlation_matrix.png")

html_sections.append("<h2>Correlation Matrix</h2>")
html_sections.append(img_to_html(path))



# =========================================================
# ROC CURVES
# =========================================================

fig = plt.figure(figsize=(8,6))

for algo in algorithms:

    fpr, tpr, _ = roc_data[algo]

    #auc_val = metrics_df[metrics_df["Algorithm"]==algo]["ROC AUC"].values[0]
    auc_val = [m["ROC AUC"] for m in full_metrics if m["Algorithm"]==algo][0]

    plt.plot(
        fpr,
        tpr,
        label=f"{algo} (AUC={auc_val:.3f})",
        color=COLORS[algo],
        linewidth=2
    )

plt.plot([0,1],[0,1],'k--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve Comparison")

plt.legend()

path = save_plot(fig,"roc_curves.png")

html_sections.append("<h2>ROC Curves</h2>")
html_sections.append(img_to_html(path))

# =========================================================
# CONVERGENCE COMPARISON
# =========================================================

fig = plt.figure(figsize=(8,5))

for algo in algorithms:

    plt.plot(
        results[algo]["global_test_acc"],
        label=algo,
        color=COLORS[algo],
        linewidth=2
    )

plt.xlabel("Communication Rounds")
plt.ylabel("Test Accuracy")
plt.title("Convergence Comparison of FL Algorithms")

plt.legend()

path = save_plot(fig,"convergence_comparison.png")

html_sections.append("<h2>Convergence Comparison</h2>")
html_sections.append(img_to_html(path))

# =========================================================
# ATTACK DETECTION RATE
# =========================================================

fig = plt.figure(figsize=(8,5))

rates = [results[a]["detection_rate"] for a in algorithms]

plt.bar(
    algorithms,
    rates,
    color=[COLORS[a] for a in algorithms]
)

plt.ylabel("Detection Rate")
plt.xlabel("Algorithm")
plt.title("Attack Detection Performance")

path = save_plot(fig,"attack_detection_rate.png")

html_sections.append("<h2>Attack Detection Rate</h2>")
html_sections.append(img_to_html(path))

# =========================================================
# RSU TRUST EVOLUTION
# =========================================================

fig = plt.figure(figsize=(8,5))

for algo in algorithms:

    plt.plot(
        results[algo]["rsu_trust_history"],
        label=algo,
        color=COLORS[algo],
        linewidth=2
    )

plt.xlabel("Rounds")
plt.ylabel("Average RSU Trust Score")

plt.title("RSU Trust Score Evolution")

plt.legend()

path = save_plot(fig,"rsu_trust_evolution.png")

html_sections.append("<h2>RSU Trust Score Evolution</h2>")
html_sections.append(img_to_html(path))


# =========================================================
# ATTACK DETECTION RATE
# =========================================================
fig = plt.figure(figsize=(8,5))

rates = [results[a]["detection_rate"] for a in algorithms]

plt.bar(
    algorithms,
    rates,
    color=[COLORS[a] for a in algorithms]
)

plt.ylabel("Detection Rate")
plt.xlabel("Algorithm")
plt.title("Attack Detection Performance")

path = save_plot(fig,"attack_detection_rate.png")

html_sections.append("<h2>Attack Detection Performance</h2>")
html_sections.append(img_to_html(path))
# =========================================================
# ATTACK RESISTANCE (GLOBAL MODEL)
# =========================================================

fig = plt.figure(figsize=(8,5))

vals = [results[a]["attack_resistance"] for a in algorithms]

plt.bar(
    algorithms,
    vals,
    color=[COLORS[a] for a in algorithms]
)

plt.ylabel("Final Global Accuracy (Under Attack)")
plt.xlabel("Algorithm")
plt.title("Attack Resistance (Global Model Robustness)")

path = save_plot(fig,"attack_resistance.png")

html_sections.append("<h2>Attack Resistance</h2>")
html_sections.append(img_to_html(path))

# =========================================================
# ATTACK IMPACT: LOCAL vs GLOBAL
# =========================================================

fig = plt.figure(figsize=(8,5))

vals = [results[a]["attack_impact"] for a in algorithms]

plt.bar(
    algorithms,
    vals,
    color=[COLORS[a] for a in algorithms]
)

plt.ylabel("Accuracy Gap")
plt.xlabel("Algorithm")
plt.title("Attack Impact on Local vs Global Models")

path = save_plot(fig,"attack_impact.png")

html_sections.append("<h2>Attack Impact on Local vs Global Models</h2>")
html_sections.append(img_to_html(path))

# =========================================================
# ATTACK SUPPRESSION OVER ROUNDS
# =========================================================

fig = plt.figure(figsize=(8,5))

for algo in algorithms:

    plt.plot(
        results[algo]["rsu_trust_history"],
        label=algo,
        color=COLORS[algo],
        linewidth=2
    )

plt.xlabel("Rounds")
plt.ylabel("RSU Trust Score")

plt.title("Attack Suppression via RSU Trust Filtering")

plt.legend()

path = save_plot(fig,"attack_suppression.png")

html_sections.append("<h2>Attack Suppression via RSU Trust</h2>")
html_sections.append(img_to_html(path))
# =========================================================
# CREATE HTML REPORT
# =========================================================

html_report = f"""
<html>
<head>
<title>Federated Learning Experiment Report</title>
</head>
<body>

<h1>Secure Hierarchical Federated Learning Results</h1>

{''.join(html_sections)}

</body>
</html>
"""

report_path = os.path.join(RESULT_DIR, "results_report.html")

with open(report_path,"w") as f:
    f.write(html_report)

print("\n All results saved successfully!")
print("Results folder:", RESULT_DIR)
print("Open this file:", report_path)