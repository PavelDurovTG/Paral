import argparse
import copy
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_linear_bn_eval
from torch.utils.data import DataLoader

from CustomRobutScaler import MyRobutScaler
from Dataset import MyDataset
from generate_data import CLASSES, FEATURES
from mahalanobis import fit_mahalanobis
from model import MLP

BATCH_SIZE = 256
BASELINE_SAMPLES = 20
SEED = 42
LR = 0.001
EPOCH = 30


def run_epoch(model, dataloader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.
    total = 0
    correct = 0

    with torch.set_grad_enabled(training):
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            loss = criterion(pred, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * y.size(0)
            correct += (pred.argmax(dim=-1) == y).sum().item()
            total += y.size(0)

    return total_loss / total, correct / total


def read_data(path):
    if not path.is_file():
        raise FileNotFoundError(f'{path}: run generate_data.py first')
    with closing(sqlite3.connect(path)) as db:
        return pd.read_sql_query('''
            SELECT samples.*, runs.split FROM samples JOIN runs USING (run_id)
            ORDER BY run_id, time_min
        ''', db)


def make_features(df):
    runs = df.groupby('run_id', sort=False)
    sample_index = runs.cumcount() + 1
    raw = df[FEATURES]
    sums = raw.where(sample_index <= BASELINE_SAMPLES, 0).groupby(df.run_id).cumsum()
    baseline = sums.div(sample_index.clip(upper=BASELINE_SAMPLES), axis=0)
    return pd.concat([raw, (raw-baseline).add_prefix('delta_')], axis=1)


def export_models(path, model, scaler, mahalanobis):
    mean, precision, threshold = mahalanobis
    modules = list(model.cpu().eval().sec)
    layers = []
    for i, layer in enumerate(modules):
        if isinstance(layer, nn.Linear):
            if i+1 < len(modules) and isinstance(modules[i+1], nn.BatchNorm1d):
                layer = fuse_linear_bn_eval(layer, modules[i+1])
            layers.append(layer)

    with torch.inference_mode():
        probe = torch.linspace(-3, 3, steps=4*layers[0].in_features).view(4, -1)
        fused = probe
        for layer in layers[:-1]:
            fused = layer(fused).relu()
        torch.testing.assert_close(layers[-1](fused), model(probe), atol=1e-5, rtol=1e-5)

    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='ascii') as f:
        print('REACTOR_MODELS_V1', len(FEATURES), BASELINE_SAMPLES, len(layers), file=f)
        for values in (scaler.medians, scaler.iqr, mean, precision, [threshold]):
            print(*np.asarray(values).ravel(), file=f)
        for layer in layers:
            print(layer.in_features, layer.out_features, file=f)
            print(*layer.weight.detach().numpy().ravel(), file=f)
            print(*layer.bias.detach().numpy(), file=f)
    tmp.replace(path)


def train(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    df = read_data(args.db)
    features = make_features(df)
    train = df.split.eq('train')
    val = df.split.eq('val')
    test = df.split.eq('test') & df.label.lt(4)

    scaler = MyRobutScaler().fit(features.loc[train])
    scaled = scaler.transform(features)
    loaders = [
        DataLoader(MyDataset(scaled.loc[mask], df.loc[mask, 'label']),
                   batch_size=BATCH_SIZE, shuffle=shuffle)
        for mask, shuffle in [(train, True), (val, False), (test, False)]
    ]
    model = MLP(features.shape[1], len(CLASSES)-1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), LR)
    criterion = nn.CrossEntropyLoss()
    best_val_loss = float('inf')
    history = []
    started = perf_counter()

    for epoch in range(args.epochs):
        train_loss, train_acc = run_epoch(model, loaders[0], criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, loaders[1], criterion, device)
        history.append(dict(train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc))
        print(f'Epoch {epoch+1:02d}/{args.epochs} | train {train_loss:.4f}, {train_acc:.2%} '
              f'| val {val_loss:.4f}, {val_acc:.2%}', flush=True)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_loss, test_acc = run_epoch(model, loaders[2], criterion, device)
    normal = df.label.eq(0)
    mahalanobis = fit_mahalanobis(scaled.loc[train & normal], scaled.loc[val & normal])
    args.output.mkdir(parents=True, exist_ok=True)
    export_models(args.output / 'models.txt', model, scaler, mahalanobis)
    report = dict(epochs=history, test_loss=test_loss, test_accuracy=test_acc,
                  seconds=perf_counter()-started, device=str(device))
    (args.output / 'training_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Known classes test accuracy: {test_acc:.2%}, {report["seconds"]:.1f} s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--db', type=Path, default=Path('data/reactor.sqlite'))
    parser.add_argument('--output', type=Path, default=Path('runs'))
    parser.add_argument('--epochs', type=int, default=EPOCH)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    train(args)
