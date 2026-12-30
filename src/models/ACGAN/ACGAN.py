from random import randint
import random
import torch
import torch.nn.functional as F
import numpy as np


# ACGAN implementation based on DrumGAN model
class ACGAN:
    def __init__(self, features_keys_order, skip_features_fake=[]) -> None:
        
        self.features_keys_order = features_keys_order
        self.skip_features_fake = skip_features_fake
        self.n_features = len(features_keys_order)
        self.key_order = list(features_keys_order.keys())

        self.labels_order = {}
        self.feature_size = []
        self.att_loss = []

        for i, att in enumerate(self.features_keys_order):
            self.feature_size.append(len(self.features_keys_order[att]["values"]))
            self.labels_order[att] = {index: label for label, index in
                                enumerate(self.features_keys_order[att]["values"])}
            # qualities can occur together, the other attributes have exactly one value
            self.att_loss.append('bce' if att == 'qualities' else 'cross-entropy')

        self.label_weights = torch.tensor(
            [1.0 for x in range(sum(self.feature_size))])

        for i, key in enumerate(self.features_keys_order):
            if self.features_keys_order[key].get('weights', None) is not None:
                shift = sum(self.feature_size[:i])
                for value, weight in self.features_keys_order[key]['weights'].items():
                    self.label_weights[shift +
                                      self.labels_order[key][value]] = weight

    def create_random_feature_vectors(self, b_size):
        input_latent = []

        for i in range(self.n_features):
            C = self.feature_size[i]
            
            if self.key_order[i] == 'qualities':
                w = np.zeros((b_size, C), dtype='float32')
                for j in range(b_size):
                    num_qualities = np.random.randint(1, 6)
                    qualities = np.random.choice(C, num_qualities, replace=False)

                    if 0 in qualities and 1 in qualities:
                        qualities = list(filter(lambda x: x != random.choice([0, 1]), qualities))
                    if 3 in qualities and 4 in qualities:
                        qualities = list(filter(lambda x: x != random.choice([3, 4]), qualities))

                    w[j, qualities] = 1
                y = torch.tensor(w).view(b_size, C)
            else:
                v = np.random.randint(0, C, b_size)
                w = np.zeros((b_size, C), dtype='float32')
                w[np.arange(b_size), v] = 1
                y = torch.tensor(w).view(b_size, C)

            input_latent.append(y)

        return torch.cat(input_latent, dim=1)

    def get_criterion(self, output_D, target, skip_features=False):
        r"""
        Compute the conditional loss between the network's output and the
        target. This loss, L, is the sum of the losses Lc of the categories
        defined in the criterion. We have:

                 | Cross entropy loss for the class c if c is attached to a
                   classification task.
            Lc = | Multi label soft margin loss for the class c if c is
                   attached to a tagging task
        """
        loss = 0
        shift = 0
        output_D = output_D.flatten(1)
        target = target.flatten(1).float()
        self.label_weights = self.label_weights.to(output_D.device)

        for i in range(self.n_features):
            C = self.feature_size[i]
            if self.key_order[i] not in self.skip_features_fake or not skip_features:
                loc_input = output_D[:, shift:shift + C]
                loc_target = target[:, shift:shift + C]
                weight = self.label_weights[shift:shift + C]

                if self.att_loss[i] == 'bce':
                    loss += F.binary_cross_entropy_with_logits(loc_input, loc_target, weight=weight)
                else:
                    # the target is one-hot, cross_entropy needs the index of the class
                    loss += F.cross_entropy(loc_input, loc_target.argmax(dim=1), weight=weight)

            shift += C
        return loss
