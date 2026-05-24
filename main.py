import os
import pickle
import argparse
import warnings
from tqdm import tqdm

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from model import CAPM_Master

warnings.simplefilter(action='ignore', category=pd.errors.SettingWithCopyWarning)
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

def calc_ic(pred, label):
    df = pd.DataFrame({'pred':pred, 'label':label.reshape(-1)})
    ic = df['pred'].corr(df['label'])
    ric = df['pred'].corr(df['label'], method='spearman')
    return ic, ric


class TrainDataset(Dataset):
    # load the dataset
    def __init__(self, x, y):#, context = 0):
        self.X = x
        self.Y = y

    # get number of items/rows in dataset
    def __len__(self):
        return len(self.Y)

    # get row item at some index
    def __getitem__(self, index):
        x = torch.FloatTensor(self.X[index])
        y = torch.FloatTensor(self.Y[index])
        return x, y


class Model():
    def __init__(self, train_feature, train_label, valid_feature, valid_label, test_feature, test_label, test_code, args):
        self.args = args
        self.epoch = args.epoch
        self.lr = args.lr
        self.device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        self.fitted = False

        train = TrainDataset(train_feature, train_label)
        train_args = dict(shuffle=True, batch_size=1, num_workers=8)
        self.train_loader = DataLoader(train, **train_args)

        val = TrainDataset(valid_feature, valid_label)
        val_args = dict(shuffle=False, batch_size=1, num_workers=8)
        self.valid_loader = DataLoader(val, **val_args)

        test = TrainDataset(test_feature, test_label)
        test_args = dict(shuffle=False, batch_size=1, num_workers=8)
        self.test_loader = DataLoader(test, **test_args)
        self.test_code = test_code

        self.save_path = args.save_path
        self.save_prefix = '{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}'.format(
            args.model_name, 
            args.seq_len, 
            args.seg_len,
            args.embed_dim,
            args.d_model,
            args.t_nhead,
            args.s_nhead,
            args.beta,
            args.t_dropout,
            args.s_dropout,
            args.k,
            args.tau,
            args.suffix)
        print(self.save_prefix)

        self.model = self.init_model()
        self.model = self.model.to(self.device)
        
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=5)


    def init_model(self):
        model = CAPM_Master(d_feat=self.args.input_dim,
                            d_model = self.args.d_model,
                            t_nhead = self.args.t_nhead,
                            s_nhead = self.args.s_nhead,
                            T_dropout_rate=self.args.t_dropout,
                            S_dropout_rate=self.args.s_dropout,
                            beta=self.args.beta,
                            gate_input_start_index=self.args.ind_dim,
                            gate_input_end_index=self.args.mkt_dim, k=self.args.k, tau=self.args.tau, seq_len=self.args.seq_len)

        return model


    def train(self):
        self.model.train()
        best_param = None

        best_ic = -np.inf
        val_metrics = []
        metrics = []
        
        # Add lists to record losses
        train_losses = []
        val_losses = []

        for i in range(self.epoch):
            train_loss = self.train_epoch(i)
            val_loss, val_metric = self.valid_epoch(i)
   
            print("Epoch %d, train_loss %.6f, valid_loss %.6f " % (i, train_loss, val_loss))
        
            # Record the losses
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_metrics.append(val_metric)

            prediction, metric = self.predict(i)
            metrics.append(metric)
            if val_metric['IC'] > best_ic:
                best_ic = val_metric['IC']
       
                checkpoint = {
                                'model_state_dict': self.model.state_dict(),
                                'optimizer_state_dict': self.optimizer.state_dict()
                            }
                torch.save(checkpoint, f'{self.save_path}{self.save_prefix}{self.args.model_name}.pth')

        with open(self.args.save_path + "map.pkl", "wb") as file:
            pickle.dump({
                "val_metrics": val_metrics,
                "metrics": metrics,
                "train_losses": train_losses,
                "val_losses": val_losses
            }, file)
        return metrics

    
    def train_epoch(self, epoch):
        self.model.train()
        losses = []

        for input, label in tqdm(self.train_loader): 
            input, label = input.squeeze(0).to(self.device), label.squeeze(0).to(self.device)
            self.optimizer.zero_grad()

            pred = self.model(input)
            loss = self.criterion(pred, label)
            losses.append(loss.item())
            loss.backward()
            self.optimizer.step()
            torch.nn.utils.clip_grad_value_(self.model.parameters(), 3.0)

            del pred

        return float(np.mean(losses))


    def valid_epoch(self, epoch):
        print("valid")
        self.model.eval()
        losses = []
        preds = []
        ic = []
        ric = []

        for input, label in tqdm(self.valid_loader): 
            input, label = input.squeeze(0).to(self.device), label.squeeze(0).to(self.device)
            pred = self.model(input)
            loss = self.criterion(pred, label)
            losses.append(loss.item())

            pred = pred.detach().cpu().numpy().reshape(-1)
            label = label.detach().cpu().numpy().reshape(-1)
            preds.append(pred)

            daily_ic, daily_ric = calc_ic(pred, label)
            ic.append(daily_ic)
            ric.append(daily_ric)
        
            del pred
            del label

        metrics = {
            'IC': np.mean(ic),
            'ICIR': np.mean(ic)/np.std(ic),
            'RIC': np.mean(ric),
            'RICIR': np.mean(ric)/np.std(ric)
        }

        print(metrics)

        return float(np.mean(losses)), metrics


    def predict(self, epoch):
        print("test")
        self.model.eval()
        
        preds = []
        ic = []
        ric = []

        map = {}
        index = 0
        for input, label in tqdm(self.test_loader):
            input, label = input.squeeze(0).to(self.device), label.squeeze(0).to(self.device)
            pred, delta_m, delta_s = self.model(input, True)


            pred = pred.detach().cpu().numpy().reshape(-1)
            label = label.detach().cpu().numpy().reshape(-1)
        
            preds.append(pred)
            
            daily_ic, daily_ric = calc_ic(pred, label)
            ic.append(daily_ic)
            ric.append(daily_ric)
            index += 1
            del pred
            del label

        predictions = pd.Series(np.concatenate(preds), index=self.test_code)
   

        metrics = {
            'IC': np.mean(ic),
            'ICIR': np.mean(ic)/np.std(ic),
            'RIC': np.mean(ric),
            'RICIR': np.mean(ric)/np.std(ric)
        }

        print(metrics)

        return np.concatenate(preds), metrics


    def load(self, path):
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])



def data_process(df, seq_len, feature_dim, test=False):
    gb = df.groupby("instrument")
    df_list = []
    for name, group in gb:
        features = group.loc[:, ['feature']].to_numpy()
        labels = group['label'].to_numpy()
        features = [features[i-seq_len:i] for i in range(seq_len, len(features) + 1)]
        group = group.iloc[seq_len-1:]
        group.drop(columns=['feature'], inplace=True)
        group['feature'] = features

        df_list.append(group)

    df = pd.concat(df_list)
    gb = df.groupby("datetime")
    features = []
    labels = []
    instruments = []
    dates = []
    ind = []

    for name, group in gb:
        feature = np.stack(group['feature'].to_numpy())
        label = group['label'].to_numpy()
        
        features.append(feature)
        labels.append(label)

        if test:
            instruments.extend(list(group.index.get_level_values('instrument')))
            dates.extend(list(group.index.get_level_values('datetime')))


    return features, labels, instruments, dates


def main(trial):
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=str, help='stock index', default='cn800', required=True)
    parser.add_argument('--model_name', type=str, help='the prediction model', required=True)
    parser.add_argument('--seq_len', type=int, help='sequence length', default=8, required=True)
    parser.add_argument('--seg_len', type=int, help='the segment length if using crossmaster', default=4)
    parser.add_argument('--pretrain_epoch', type=int, help='number of pretrain epochs', default=5)
    parser.add_argument('--epoch', type=int, help='number of epochs', default=40)
    parser.add_argument('--lr', type=float, help='learning rate', default=1e-5)
    parser.add_argument('--input_dim', type=int, help='feature dimension', default=158)
    parser.add_argument('--d_model', type=int, help='hidden dimension', default=256)
    parser.add_argument('--ind_dim', type=int, help='individual stock feature dimension', default=158)
    parser.add_argument('--mkt_dim', type=int, help='market feature dimension', default=221)
    parser.add_argument('--industry_dim', type=int, help='industry one-hot encode feature dimension', default=0)
    parser.add_argument('--ind_output_dim', type=int, help='output dimension for industry gate in crossindustrygate', default=1)
    parser.add_argument('--hid_dim', type=int, help='hidden dimension for industry gate in crossindustrygate', default=16)
    parser.add_argument('--save_path', type=str, help='model save path', default='./model/')
    parser.add_argument('--t_nhead', type=int, help="temporal attention number of head", default=4)
    parser.add_argument('--s_nhead', type=int, help="stock atttention number of head", default=2)
    parser.add_argument('--t_dropout', type=float, help="dropout in time attention", default=0.5)
    parser.add_argument('--s_dropout', help="dropout in stock attention network", default=0.5)
    parser.add_argument('--loss_weight', type=float, help="customized loss weight", default=1.0)
    parser.add_argument('--beta', type=int, default=2)
    parser.add_argument('--k', type=int, help="keep top k attention", default=150)
    parser.add_argument('--tau', type=float, help="temperature for controlling gumble distribution", default=0.1)
    parser.add_argument('--tau_decay', type=float, help="decay of temperature", default=0.95)
    parser.add_argument('--min_tau', type=float, default=0.1)
    parser.add_argument('--bucket_size', type=int, help="Size of bucket in crossfiltermaster", default=20)
    parser.add_argument('--hash', type=int, help="Number of hashes in crossfiltermaster", default=6)
    parser.add_argument('--gpu', type=int, help='the gpu device number', required=True)
    parser.add_argument('--suffix', type=str, help='model_name_suffix')
    parser.add_argument('--embed_dim', type=int, default=64)
    parser.add_argument('--pred_len', type=int, default=1, help='prediction sequence length')
    parser.add_argument('--frequency', type=str, default="low", help='frequency')

    # PatchTST
    parser.add_argument('--fc_dropout', type=float, default=0.05, help='fully connected dropout')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')
    parser.add_argument('--patch_len', type=int, default=5, help='patch length')
    parser.add_argument('--patch_len_ls', type=int, nargs='+', help='patch lengths for multi patches')
    parser.add_argument('--stride', type=int, default=5, help='stride')
    parser.add_argument('--stride_ls', type=int, nargs='+', help='stride lengths for multi patches')
    parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
    parser.add_argument('--revin', type=int, default=0, help='RevIN; True 1 False 0')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--decomposition', type=int, default=0, help='decomposition; True 1 False 0')
    parser.add_argument('--kernel_size', type=int, default=25, help='decomposition-kernel')
    parser.add_argument('--individual', type=int, default=0, help='individual head; True 1 False 0')
    parser.add_argument('--cutoff_freq', type=float, default = 1/24)
    parser.add_argument('--sample_rate', type=int, default = 1)

    # Formers 
    parser.add_argument('--embed_type', type=int, default=0, help='0: default 1: value embedding + temporal embedding + positional embedding 2: value embedding + temporal embedding 3: value embedding + positional embedding 4: value embedding')
    parser.add_argument('--enc_in', type=int, default=158, help='encoder input size') # DLinear with --individual, use this hyperparameter as the number of channels
    parser.add_argument('--c_out', type=int, default=158, help='output size')
    parser.add_argument('--n_heads', type=int, default=4, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=1, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--m_layers', type=int, default=1, help='num of multi layers')
    parser.add_argument('--d_ff', type=int, default=512, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')

    # wavelet
    parser.add_argument('--wavelet', type=str, default='db1',  help='wavelet transform wave type')
    parser.add_argument('--wavelet_level', type=int, default=1, help='Decomposition level of wavelet transform')

    # non-station module / statistics prediction module config
    parser.add_argument('--j', type=int, default=0)
    parser.add_argument('--learnable', action='store_true', default=False)
    parser.add_argument('--dr', type=float, default=0.05)
    parser.add_argument('--pre_epoch', type=int, default=5)
    parser.add_argument('--twice_epoch', type=int, default=1)
    parser.add_argument('--use_norm', type=str, default='sliding')
    parser.add_argument('--kernel_len', type=int, default=7)
    parser.add_argument('--hkernel_len', type=int, default=5)
    parser.add_argument('--station_lr', type=float, default=0.0001)
    parser.add_argument('--station_type', type=str, default='adaptive')
    parser.add_argument('--pd_ff', type=int, default=1024, help='dimension of fcn')
    parser.add_argument('--pd_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--pe_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--covariate', action='store_true', help='use cov', default=False)
    parser.add_argument('--flash_attention', action='store_true', help='flash attention', default=False)


    # TimePerceiver
    parser.add_argument('--num_latents', type=int, default=8)
    parser.add_argument('--latent_dim', type=int, default=128)
    parser.add_argument('--latent_d_ff', type=int, default=256)
    parser.add_argument('--use_latent', type=int, default=1)
    parser.add_argument('--generalized', type=int, default=1)
    parser.add_argument('--standard', type=int, default=0)
    parser.add_argument('--num_latent_blocks', type=int, default=1)
    parser.add_argument('--query_share', type=int, default=1)
    parser.add_argument('--separate_ratio', type=float, default=1.0)

    args = parser.parse_args()

    args.save_path += args.index + "/" + args.model_name + "_" + args.suffix + "/" + str(trial) + "/"

    os.makedirs(args.save_path, exist_ok=True)

    universe = args.index

    df_train = pd.read_pickle(f'data/{universe}/train.pkl')
    df_valid = pd.read_pickle(f'data/{universe}/valid.pkl')
    df_test = pd.read_pickle(f'data/{universe}/test.pkl')
    
    df_train.dropna(axis=1, how='all', inplace=True)
    df_valid.dropna(axis=1, how='all', inplace=True)
    df_test.dropna(axis=1, how='all', inplace=True)

    df_train.dropna(inplace=True)
    df_valid.dropna(inplace=True)
    df_test.dropna(inplace=True)
    
    train_x, train_y, _, _ = data_process(df_train, args.seq_len, args.ind_dim)
    valid_x, valid_y, _, _ = data_process(df_valid, args.seq_len, args.ind_dim)
    test_x, test_y, test_code, test_date = data_process(df_test, args.seq_len, args.ind_dim, test=True)
    label = np.vstack(test_y).squeeze(-1)

    model = Model(train_x, train_y, valid_x, valid_y, test_x, test_y, test_code, args)
    metrics = model.train()
    prediction, metrics = model.predict(args.epoch - 1)


    with open(args.save_path + args.suffix + "_metrics.pkl", "wb") as f:
        pickle.dump(metrics, f)

    df = pd.DataFrame({'date': test_date, 'code': test_code, 'pred': prediction, 'label': label})
    df.to_csv(args.save_path + args.suffix + "_result.csv", index=False)


if __name__ == "__main__":
    for i in range(5):  
        main(i)




