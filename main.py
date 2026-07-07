from model.baseline import CNNEncoder, PatchEmbedding, CNNLSTM, TransformerEncoder, LSTMEncoder
from model.baseline import SupervisedNet, BaselineTrainer



from torch.utils.data import DataLoader, Subset

from datasets import load_dataset

from load_dataset import SupervisedDataset, extract_feature, sanity_classif, dataset_loading

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split


import logging
import os, sys
import json

import torch
import random
from time import time

from huggingface_hub import hf_hub_download

import argparse

from copy import deepcopy

import matplotlib.pyplot as plt

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"


SEED = 123
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

parser = argparse.ArgumentParser()
# data
parser.add_argument('--dataset',    choices=["wesad", "kemocon"], default="wesad")
parser.add_argument('--label',      default="stress")
parser.add_argument('--n_class',    type=int, default=3)
parser.add_argument('--modalities', nargs='+', default=["eda", "bvp", "temp", "acc_x", "acc_y", "acc_z"])
parser.add_argument('--win',        type=int, default=60)
parser.add_argument('--hop',        type=int, default=3)
parser.add_argument('--subject',    nargs='+', default=None)
parser.add_argument('--noise',      action="store_true")
# model
parser.add_argument('--encoder_type', choices=["cnn"], default="cnn")
parser.add_argument('--d_model',   type=int,   default=128)
parser.add_argument('--n_layers',  type=int,   default=6)
parser.add_argument('--n_head',    type=int,   default=4)
parser.add_argument('--n_block',   type=int,   default=1)
parser.add_argument('--n_filt',    type=int,   default=32)
# dropout
parser.add_argument('--p_encoder', type=float, default=0.1)
parser.add_argument('--p_transf',  type=float, default=0.1)
parser.add_argument('--p_head',    type=float, default=0.3)
# training
parser.add_argument('--epochs',          type=int,   default=20)
parser.add_argument('--lr',              type=float, default=1e-4)
parser.add_argument('--weight_decay',    type=float, default=0.01)
parser.add_argument('--batch_size',      type=int,   default=128)
parser.add_argument('--use_scheduler',   action='store_true')
parser.add_argument('--use_class_weight', action='store_true')
parser.add_argument('--use_validation',  action='store_true')
parser.add_argument('--size_val',        type=float, default=0.1)
parser.add_argument('--ea_epoch',        type=int,   default=15)
parser.add_argument('--seed',            type=int,   default=42)
parser.add_argument('--save',            action='store_true')
# finetuning
parser.add_argument('--finetune',        action='store_true')
parser.add_argument('--finetune_ratio',  type=float, default=0.01)
parser.add_argument('--lr_finetune',     type=float, default=5e-5)
parser.add_argument('--epoch_finetune',  type=int,   default=5)
# loss
parser.add_argument('--focal_loss',  action='store_true')
parser.add_argument('--focal_gamma', type=float, default=2.0)
# logging
parser.add_argument('--run_name', default='', help='Prefix for log/perf file names')
parser.add_argument('--log_dir',  default='logs', help='Directory for log files')


if __name__ == "__main__":

    args = parser.parse_args()

    prefix = f"{args.run_name}_" if args.run_name else ""

    os.makedirs(args.log_dir, exist_ok=True)
    existing = [d for d in os.listdir(args.log_dir) if d.startswith("job_")]
    #job_id = (max((int(d.split("_")[-1]) for d in existing), default=-1)) + 1
    job_dir = os.path.join(args.log_dir, f"job_{prefix}")
    os.makedirs(job_dir, exist_ok=True)
    _log_out = open(f"{job_dir}/{prefix}output.log", "w", buffering=1)
    sys.stdout = _log_out
    sys.stderr = _log_out

    SEED = args.seed

    set_seed(SEED)

    logger = logging.getLogger("expe-logger")
    logger.setLevel(logging.DEBUG)
    file_handler = logging.FileHandler(f'{job_dir}/{prefix}expe.log')
    logger.addHandler(file_handler)
        
    dataset    = args.dataset
    n_class    = args.n_class
    label_type = args.label
    modalities = args.modalities
    modality_encoder = modalities
    win, hop   = args.win, args.hop

    df = dataset_loading(dataset, win, hop, 120, noise=args.noise)


    


    logger.info("Data loaded!")


    acc, mf1, wf1 = [], [], []

    if args.subject == None:
        loso_user = df['user'].unique()
    else:
        loso_user = args.subject
    
    

    print("Loso user", loso_user)



    epochs        = args.epochs
    lr            = args.lr
    weight_decay  = args.weight_decay
    batch_size    = args.batch_size
    finetune      = args.finetune
    finetune_ratio = args.finetune_ratio
    lr_finetune   = args.lr_finetune
    epoch_finetune = args.epoch_finetune
    use_scheduler  = args.use_scheduler
    p_encoder, p_transf, p_head = args.p_encoder, args.p_transf, args.p_head
    p_aug          = 0.0
    use_class_weight = args.use_class_weight
    use_validation = args.use_validation
    size_val       = args.size_val
    ea_epoch       = args.ea_epoch
    encoder_type   = args.encoder_type
    n_filt         = args.n_filt
    n_block        = args.n_block
    d_model        = args.d_model
    n_layers       = args.n_layers
    n_head         = args.n_head
    ffn_dim        = 4 * d_model
    dim_fuse       = "feature"
    downsample     = True





    scheduler_param = {
        "warmup": False,
        "T_warmup": 15,
        "T_max": epochs,
        "eta_min": 1e-5
    }

    print(vars(args))

    with open(f'{job_dir}/config.json', 'w') as fp:
        json.dump(vars(args), fp, indent=2)
    
    perf = {s:[] for s in loso_user}

    #['10' '11' '13' '14' '15' '16' '17' '2' '3' '4' '5' '6' '7' '8' '9']
    logger.info("\nStarting training")
    start = time()

    for idx_u, u in enumerate(loso_user):
    

        print("-"*10, f"User {u} ({idx_u+1}|{len(loso_user)})", 10*"-")

        dataset_train = SupervisedDataset(df[df["user"]!=u], label_type, n_class, modalities=modalities, downsample=downsample)
        dataset_test = SupervisedDataset(df[df["user"]==u], label_type, n_class, modalities=modalities, downsample=downsample)

        set_seed(SEED)

        


        if use_validation:
            label_user_index = np.array([str(l) + "-" + str(u) for l,u in zip(dataset_train.label, dataset_train.user)])
            train_index, val_index = train_test_split(
                np.arange(len(dataset_train)), test_size=size_val, stratify=label_user_index, shuffle=True, random_state=42
            )

            val_dataset = deepcopy(dataset_train)

            dataset_train.select_subset(train_index)
            val_dataset.select_subset(val_index)
        else:
            val_dataset = None


        if finetune:
            test_index, finetune_index = train_test_split(
                np.arange(len(dataset_test)),
                test_size=finetune_ratio,
                stratify=dataset_test.label,
                random_state=args.seed,
                shuffle=True,
            )
            dataset_finetune = deepcopy(dataset_test)
            dataset_test.select_subset(test_index)
            dataset_finetune.select_subset(finetune_index)


        print("Train dataset N =", len(dataset_train))
        print("Distribution = ")
        unique_value, count = np.unique(dataset_train.label, return_counts=True)
        for uv, c in zip(unique_value, count) :
            print(f"{uv} : {c*100/len(dataset_train):.2f} %")
        print()

        if use_validation:
            print("Validation dataset N =", len(val_dataset))
            print("Distribution = ")
            unique_value, count = np.unique(val_dataset.label, return_counts=True)
            for uv, c in zip(unique_value, count) :
                print(f"{uv} : {c*100/len(val_dataset):.2f} %")
            print()

        if finetune:
            print("Finetune dataset N =", len(dataset_finetune))
            print("Distribution = ")
            unique_value, count = np.unique(dataset_finetune.label, return_counts=True)
            for uv, c in zip(unique_value, count) :
                print(f"{uv} : {c*100/len(dataset_finetune):.2f} %")
            print()


        print("Test dataset N =", len(dataset_test))
        print("Distribution = ")
        unique_value, count = np.unique(dataset_test.label, return_counts=True)
        for uv, c in zip(unique_value, count) :
            print(f"{uv} : {c*100/len(dataset_test):.2f} %")
        print()



        # sample_encoder = CNNLSTM(
        #     modalities=modalities, hidden_dim=d_model, return_seq=False, 
        #     n_layers=n_layers, bidirectional=bidirectional, p=p_encoder,
        #     use_batchnorm=True
        # )

        encoder = CNNEncoder(
            modalities=modality_encoder, n_block=n_block, n_filt=n_filt*3,
            p_encoder=p_encoder, dim_fuse=dim_fuse, hidden_dim=d_model, max_len=1024
        )

        sample_encoder = TransformerEncoder(
            modalities=modality_encoder, encoder=encoder,
            d_model=d_model, ffn_dim=ffn_dim, nhead=n_head, num_layers=n_layers,
            p_transf=p_transf, return_seq=False
        )

        model = SupervisedNet(
            encoder=sample_encoder,
            output_dim=n_class,
            dropout=p_head
        )

        print("Number of parameters = ", sum(p.numel() for p in model.parameters()))
        print("Number of parameters = ", sum(p.numel() for p in sample_encoder.parameters()))
        print("Number of parameters = ", sum(p.numel() for p in encoder.parameters()))

        model_path = os.path.join(job_dir, f"model_{u}.pth") if args.save else f"model_{u}.pth"
        trainer = BaselineTrainer(model, device, save=args.save, model_name=model_path)
        trainer.fit(
            dataset_train, val_dataset=val_dataset, n_epochs=epochs,
            batch_size=batch_size, weight_decay=weight_decay, lr=lr,
            p_aug=p_aug, ea_epoch=ea_epoch, verbose=1,
            use_scheduler=use_scheduler, scheduler_params=scheduler_param,
            use_class_weight=use_class_weight,
            use_focal_loss=args.focal_loss, focal_gamma=args.focal_gamma
        )

        trainer.model.load_state_dict(trainer.best_model)

        if finetune:

            print("Performance pre-fine tuning")

            target, pred, _ = trainer.predict(dataset_test)
            print(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
            print(f"Macro f1-score = {f1_score(target, pred, average='macro')*100:.2f}")
            print(f"Weighted f1-score = {f1_score(target, pred, average='weighted')*100:.2f}")
            print()
            print(confusion_matrix(target, pred))
            print()

            print(f"Finetuning on {finetune_ratio*100} % of the heldout data")

            # for p in trainer.model.encoder.parameters():
            #     p.requires_grad = False

            trainer.fit(
                dataset_finetune, val_dataset=None, n_epochs=epoch_finetune, 
                batch_size=16, weight_decay=0, lr=lr_finetune, 
                p_aug=0, ea_epoch=epoch_finetune, verbose=1,
                use_scheduler=False, scheduler_params=None
            )

        target, pred, _ = trainer.predict(dataset_test)

        print(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
        print(f"Macro f1-score = {f1_score(target, pred, average='macro')*100:.2f}")
        print(f"Weighted f1-score = {f1_score(target, pred, average='weighted')*100:.2f}")
        print()
        print(confusion_matrix(target, pred))
        print()

        # target_train, pred_train, _ = trainer.predict(dataset_train)
        # print(confusion_matrix(target_train, pred_train))

        logger.info("-"*10 + f"User {u} ({idx_u+1}|{len(loso_user)})" + 10*"-")
        logger.info(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
        logger.info(f"Macro f1-score = {f1_score(target, pred, average='macro')*100:.2f}")
        logger.info(f"Weighted f1-score = {f1_score(target, pred, average='weighted')*100:.2f}")
        logger.info(confusion_matrix(target, pred))


        acc.append(accuracy_score(target, pred))
        mf1.append(f1_score(target, pred, average="macro"))
        wf1.append(f1_score(target, pred, average="weighted"))

        perf[u] = [acc[-1], mf1[-1], wf1[-1]]
        

    print(f"Accuracy {np.mean(acc):.3f} / {np.std(acc):.3f}")
    print(f"Macro F1-score {np.mean(mf1):.3f} / {np.std(mf1):.3f}")
    print(f"Weighted F1-score {np.mean(wf1):.3f} / {np.std(wf1):.3f}")

    logger.info("\nFinal result")
    logger.info(f"Accuracy {np.mean(acc)*100:.2f} / {np.std(acc)*100:.2f}")
    logger.info(f"Macro F1-score {np.mean(mf1)*100:.2f} / {np.std(mf1)*100:.2f}")
    logger.info(f"Weighted F1-score {np.mean(wf1)*100:.2f} / {np.std(wf1)*100:.2f}")

    with open(f'{job_dir}/{prefix}perf.json', 'w') as fp:
        json.dump(perf, fp)


    logger.info("Training done")
    logger.info(f"{int((time() - start)/60)} minutes")

