import os
import cifar10.model_loader
from models.registry import load as load_registered

def load(dataset, model_name, model_file, data_parallel=False):
    if dataset == 'cifar10':
        try:
            net = cifar10.model_loader.load(model_name, model_file, data_parallel)
        except (KeyError, ValueError):
            net = load_registered(
                model_name, dataset=dataset, checkpoint=model_file, data_parallel=data_parallel
            )
    else:
        net = load_registered(model_name, dataset=dataset, checkpoint=model_file)
    return net
