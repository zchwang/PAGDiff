import pandas as pd
import numpy as np
import torch as th
import os, sys, yaml
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.data import ProteinLigandDatasets
from utils.training_utils import run_epoch_training, run_epoch_eval, EarlyStopping, write_logfile
from models.model import PocketAwareDiffusion
from models.molgeo_model import LigandGeometricMDN
from argparse import RawDescriptionHelpFormatter
import argparse

if __name__ == "__main__":
    d = "Training PAGDiff ..."

    parser = argparse.ArgumentParser(description=d, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("-data_fpath", type=str, default="PDBbind2020_pagdiff_features.npy",
                         help="Path to the input feature file for training")
    parser.add_argument("-split_fpath", type=str, default="data_split.npy",
                         help="Path to the dataset split file (train/val/test indices).")
    parser.add_argument("-config_fpath", type=str, default="config.yml",
                         help="Path to the PAGDiff configuration file.")
    parser.add_argument("-molgeo_fpath", type=str, default="MolGeo_saved_model.pt",
                         help="Path to the pretrained MolGeo model.")
    parser.add_argument("-molgeo_weight", type=float, default=0.001,
                         help="Weight of the MolGeo loss term.")
    parser.add_argument("-epochs", type=int, default=200,
                         help="Maximum epochs.")
    parser.add_argument("-device", type=str, default="cuda:0",
                        help="Device to run the model on (e.g., 'cuda:0' or 'cuda:1').")
    parser.add_argument("-out_dpath", type=str, default="outputs",
                        help="Directory for saving outputs.")
    args = parser.parse_args()

    patience = 30
    min_delta = 0.001
    weight_decay = 1e-5

    device = args.device
    out_dpath = args.out_dpath
    os.makedirs(out_dpath, exist_ok=True)

    with open(args.config_fpath) as f:
        config = yaml.safe_load(f)
    pagdiff_config = config["pagdiff"]["train"]
    molgeo_config = config["molgeo"]

    pldata = ProteinLigandDatasets(args.data_fpath, args.split_fpath, pagdiff_config["batch_size"])
    train_dataloader, final_valid_keys, valid_dataloader = pldata.get_dataloader()
   
    molgeo_model = LigandGeometricMDN(
        config=molgeo_config
    ).to(device)
    molgeo_model.load_state_dict(th.load(args.molgeo_fpath, map_location=device))
    for p in molgeo_model.parameters():
        p.requires_grad = False

    model = PocketAwareDiffusion(
        config=pagdiff_config,
        molgeo_model=molgeo_model,
        molgeo_weight=args.molgeo_weight,
        device=device
    ).to(device)

    optimizer = th.optim.AdamW(model.parameters(), lr=pagdiff_config["lr"], betas=(0.9, 0.999), eps=1e-6, weight_decay=weight_decay)
    scheduler = th.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=0.8,
        patience=10,
        min_lr=1e-8
    )

    if os.path.exists(f"{out_dpath}/cur_state.pth"):
        ckp = th.load(f"{out_dpath}/cur_state.pth", map_location=device)
        model.load_state_dict(ckp["model"])
        optimizer.load_state_dict(ckp["optimizer"])
        scheduler.load_state_dict(ckp["scheduler"])

    record_data = []
    init_epoch = 0
    if os.path.exists(f"{out_dpath}/logfile"):
        log = pd.read_csv(f"{out_dpath}/logfile", index_col=0)
        record_data = log.values.tolist()
        init_epoch = int(record_data[-1][0] + 1)
    
    best_results = None
    stop = EarlyStopping(patience, min_delta)
    for epoch in range(init_epoch, args.epochs):
        print("epoch:", epoch)
        train_loss = run_epoch_training(epoch, model, train_dataloader, optimizer, device)
        valid_loss = run_epoch_eval(epoch, model, valid_dataloader, device)
        scheduler.step(valid_loss[-1]) 

        is_bestmodel, stopping = stop.check(epoch, valid_loss[-1])

        record_data.append(np.concatenate([np.array([epoch]), train_loss, valid_loss], axis=0))
        write_logfile(epoch, record_data, f"{out_dpath}/logfile")
        th.save({"model": model.state_dict(),
                 "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict()},
                 f"{out_dpath}/cur_state.pth")
        
        if is_bestmodel == True:
            bestmodel = model.state_dict().copy()
            th.save(bestmodel, f"{out_dpath}/saved_model.pth")

        if stopping == True or epoch == (args.epochs-1):
            print("EarlyStopping !")
            break

