import numpy as np
import torch
from utils.utils import *
import os
from datasets.dataset_generic import save_splits
from models.model_mil import MIL_fc, MIL_fc_mc
from models.model_clam import CLAM_MB, CLAM_SB,CLAM_transformer
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, accuracy_score, classification_report
from sklearn.metrics import auc as calc_auc
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

class Accuracy_Logger(object):
    """Accuracy logger"""
    def __init__(self, n_classes):
        super(Accuracy_Logger, self).__init__()
        self.n_classes = n_classes
        self.initialize()

    def initialize(self):
        self.data = [{"count": 0, "correct": 0} for i in range(self.n_classes)]
    
    def log(self, Y_hat, Y):
        Y_hat = int(Y_hat)
        Y = int(Y)
        self.data[Y]["count"] += 1
        self.data[Y]["correct"] += (Y_hat == Y)
    
    def log_batch(self, Y_hat, Y):
        Y_hat = np.array(Y_hat).astype(int)
        Y = np.array(Y).astype(int)
        for label_class in np.unique(Y):
            cls_mask = Y == label_class
            self.data[label_class]["count"] += cls_mask.sum()
            self.data[label_class]["correct"] += (Y_hat[cls_mask] == Y[cls_mask]).sum()
    
    def get_summary(self, c):
        count = self.data[c]["count"] 
        correct = self.data[c]["correct"]
        
        if count == 0: 
            acc = None
        else:
            acc = float(correct) / count
        
        return acc, correct, count

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=20, stop_epoch=50, verbose=False):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 20
            stop_epoch (int): Earliest epoch possible for stopping
            verbose (bool): If True, prints a message for each validation loss improvement. 
                            Default: False
        """
        self.patience = patience
        self.stop_epoch = stop_epoch
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf

    def __call__(self, epoch, val_loss, model, ckpt_name = 'checkpoint.pt'):

        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, ckpt_name)
        elif score < self.best_score:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience and epoch > self.stop_epoch:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, ckpt_name)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, ckpt_name):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), ckpt_name)
        self.val_loss_min = val_loss

def train(datasets, cur, args):
    """   
        train for a single fold
    """
    print('\nTraining Fold {}!'.format(cur))
    writer_dir = os.path.join(args.results_dir, str(cur))
    if not os.path.isdir(writer_dir):
        os.mkdir(writer_dir)

    if args.log_data:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter(writer_dir, flush_secs=15)

    else:
        writer = None

    print('\nInit train/val/test splits...', end=' ')
    train_split, val_split, test_split = datasets
    save_splits(datasets, ['train', 'val', 'test'], os.path.join(args.results_dir, 'splits_{}.csv'.format(cur)))
    print('Done!')
    print("Training on {} samples".format(len(train_split)))
    print("Validating on {} samples".format(len(val_split)))
    print("Testing on {} samples".format(len(test_split)))
    
    '''
    label_dict = {
    'Adenocarcinoma NOS': 0,
    'Adenoma-like adenocarcinoma': 1,
    'Micropapullary adenocarcinoma': 2,
    'Mucinous adenocarcinoma': 3,
    'Serrated adenocarcinoma': 4,
    'Signet-ring cell carcinoma': 5,
    'Undifferentiated carcinoma': 6,
    'Adenoma': 7,
    'Normal': 8
    }
    
    # WEIGHTED LOSS
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = torch.ones(len(label_dict), device=device)  
    weights[label_dict['Adenoma']] = 20.0   
    weights[label_dict['Normal']] = 20.0    
    '''

    print('\nInit loss function...', end=' ')
    if args.bag_loss == 'svm':
        from topk.svm import SmoothTop1SVM
        loss_fn = SmoothTop1SVM(n_classes = args.n_classes)
        if device.type == 'cuda':
            loss_fn = loss_fn.cuda()
    else:
        loss_fn = nn.CrossEntropyLoss()
        
        #loss_fn = nn.CrossEntropyLoss(weight=weights)


        

    print('Done!')
    
    print('\nInit Model...', end=' ')
    model_dict = {"dropout": args.drop_out, 'n_classes': args.n_classes}
    
    if args.model_size is not None and args.model_type != 'mil':
        model_dict.update({"size_arg": args.model_size})
    
    if args.model_type in ['clam_sb', 'clam_mb']:
        if args.subtyping:
            model_dict.update({'subtyping': True})
        
        if args.B > 0:
            model_dict.update({'k_sample': args.B})
        
        if args.inst_loss == 'svm':
            from topk.svm import SmoothTop1SVM
            instance_loss_fn = SmoothTop1SVM(n_classes = 2)
            if device.type == 'cuda':
                instance_loss_fn = instance_loss_fn.cuda()
        else:
            instance_loss_fn = nn.CrossEntropyLoss()
        
        if args.model_type =='clam_sb':
            model = CLAM_SB(**model_dict, instance_loss_fn=instance_loss_fn)
        elif args.model_type == 'clam_mb':
            model = CLAM_MB(**model_dict, instance_loss_fn=instance_loss_fn)
        else:
            raise NotImplementedError
            
        model = CLAM_transformer(**model_dict, instance_loss_fn=instance_loss_fn)  
    
    else: # args.model_type == 'mil'
        if args.n_classes > 2:
            model = MIL_fc_mc(**model_dict)
        else:
            model = MIL_fc(**model_dict)
    
    model.relocate()
    print('Done!')
    print_network(model)

    print('\nInit optimizer ...', end=' ')
    optimizer = get_optim(model, args)
    print('Done!')
    
    print('\nInit Loaders...', end=' ')
    train_loader = get_split_loader(train_split, training=True, testing = args.testing, weighted = args.weighted_sample)
    val_loader = get_split_loader(val_split,  testing = args.testing)
    test_loader = get_split_loader(test_split, testing = args.testing)
    print('Done!')

    print('\nSetup EarlyStopping...', end=' ')
    if args.early_stopping:
        early_stopping = EarlyStopping(patience = 20, stop_epoch=50, verbose = True)

    else:
        early_stopping = None
    print('Done!')

    for epoch in range(args.max_epochs):
        if args.model_type in ['clam_sb', 'clam_mb'] and not args.no_inst_cluster:     
            train_loop_clam(epoch, model, train_loader, optimizer, args.n_classes, args.bag_weight, writer, loss_fn)
            stop = validate_clam(cur, epoch, model, val_loader, args.n_classes, 
                early_stopping, writer, loss_fn, args.results_dir)
        
        else:
            train_loop(epoch, model, train_loader, optimizer, args.n_classes, writer, loss_fn)
            stop = validate(cur, epoch, model, val_loader, args.n_classes, 
                early_stopping, writer, loss_fn, args.results_dir)
        
        if stop: 
            break

    if args.early_stopping:
        model.load_state_dict(torch.load(os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))))
    else:
        torch.save(model.state_dict(), os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur)))

    _, val_error, val_auc, _= summary(model, val_loader, args.n_classes)
    print('Val error: {:.4f}, ROC AUC: {:.4f}'.format(val_error, val_auc))

    results_dict, test_error, test_auc, acc_logger = summary(model, test_loader, args.n_classes)
    print('Test error: {:.4f}, ROC AUC: {:.4f}'.format(test_error, test_auc))

    for i in range(args.n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
        
        if acc is None:
            acc = 0.0

        if writer:
            writer.add_scalar('final/test_class_{}_acc'.format(i), acc, 0)

    if writer:
        writer.add_scalar('final/val_error', val_error, 0)
        writer.add_scalar('final/val_auc', val_auc, 0)
        writer.add_scalar('final/test_error', test_error, 0)
        writer.add_scalar('final/test_auc', test_auc, 0)
        writer.close()
    return results_dict, test_auc, val_auc, 1-test_error, 1-val_error 


def train_loop_clam(epoch, model, loader, optimizer, n_classes, bag_weight, writer = None, loss_fn = None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    inst_logger = Accuracy_Logger(n_classes=n_classes)
    
    train_loss = 0.
    train_error = 0.
    train_inst_loss = 0.
    inst_count = 0

    print('\n')
    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        logits, Y_prob, Y_hat, _, instance_dict = model(data, label=label, instance_eval=True)
        
        print(Y_hat, label)

        acc_logger.log(Y_hat, label)
        loss = loss_fn(logits, label)
        loss_value = loss.item()

        instance_loss = instance_dict['instance_loss']
        inst_count+=1
        instance_loss_value = instance_loss.item()
        train_inst_loss += instance_loss_value
        
        total_loss = bag_weight * loss + (1-bag_weight) * instance_loss 

        inst_preds = instance_dict['inst_preds']
        inst_labels = instance_dict['inst_labels']
        inst_logger.log_batch(inst_preds, inst_labels)

        train_loss += loss_value
        if (batch_idx + 1) % 20 == 0:
            print('batch {}, loss: {:.4f}, instance_loss: {:.4f}, weighted_loss: {:.4f}, '.format(batch_idx, loss_value, instance_loss_value, total_loss.item()) + 
                'label: {}, bag_size: {}'.format(label.item(), data.size(0)))

        error = calculate_error(Y_hat, label)
        train_error += error
        
        # backward pass
        total_loss.backward()
        # step
        optimizer.step()
        optimizer.zero_grad()

    # calculate loss and error for epoch
    train_loss /= len(loader)
    train_error /= len(loader)
    
    if inst_count > 0:
        train_inst_loss /= inst_count
        print('\n')
        for i in range(2):
            acc, correct, count = inst_logger.get_summary(i)
            print('class {} clustering acc {}: correct {}/{}'.format(i, acc, correct, count))

    print('Epoch: {}, train_loss: {:.4f}, train_clustering_loss:  {:.4f}, train_error: {:.4f}'.format(epoch, train_loss, train_inst_loss,  train_error))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
        if writer and acc is not None:
            writer.add_scalar('train/class_{}_acc'.format(i), acc, epoch)

    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)
        writer.add_scalar('train/clustering_loss', train_inst_loss, epoch)



def train_loop_9cls(epoch, model, loader, optimizer, n_classes, writer = None, loss_fn = None):   
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    model.train()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    train_loss = 0.
    train_error = 0.
    
    lambda_oe = 0.5 

    print('\n')
    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)

        logits, Y_prob, Y_hat, _, _ = model(data)
        
        acc_logger.log(Y_hat, label)

        probs = F.softmax(logits, dim=1)
        uniform_dist = torch.full_like(probs, 1.0 / probs.size(1))

        mask_ood = (label == 7)# | (label == 8)
        mask_in = ~mask_ood

        # ID samples use CE loss
        if mask_in.sum() > 0:
            loss_in = F.cross_entropy(logits[mask_in], label[mask_in])
        else:
            loss_in = torch.tensor(0.0, device=device)

        # OOD samples use KL
        if mask_ood.sum() > 0:
            probs_ood = probs[mask_ood]
            uniform_ood = uniform_dist[mask_ood]
            loss_oe = F.kl_div(probs_ood.log(), uniform_ood, reduction='batchmean')
        else:
            loss_oe = torch.tensor(0.0, device=device)

        loss = loss_in + lambda_oe * loss_oe
        loss_value = loss.item()
        

        
        
        train_loss += loss_value
        if (batch_idx + 1) % 20 == 0:
            print('batch {}, loss: {:.4f}, label: {}, bag_size: {}'.format(batch_idx, loss_value, label.item(), data.size(0)))
           
        error = calculate_error(Y_hat, label)
        train_error += error
        
        # backward pass
        loss.backward()
        # step
        optimizer.step()
        optimizer.zero_grad()

    # calculate loss and error for epoch
    train_loss /= len(loader)
    train_error /= len(loader)

    print('Epoch: {}, train_loss: {:.4f}, train_error: {:.4f}'.format(epoch, train_loss, train_error))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
        if writer:
            writer.add_scalar('train/class_{}_acc'.format(i), acc, epoch)

    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)


def train_loop_oe(epoch, model, loader, optimizer, n_classes, writer = None, loss_fn = None, lambda_oe=0.3):

    # train loop include OOD
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()

    acc_logger = Accuracy_Logger(n_classes=n_classes)
    train_loss = 0.
    train_error = 0.

    id_classes = list(range(7))   
    ood_classes = [7, 8]     
    print(loss_fn) 


    print('\n')
    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)

        logits, Y_prob, Y_hat, _, _ = model(data)

        # OOD
        id_mask = torch.isin(label, torch.tensor(id_classes, device=device))
        ood_mask = torch.isin(label, torch.tensor(ood_classes, device=device))

        loss_in = torch.tensor(0., device=device)
        loss_oe = torch.tensor(0., device=device)

        if id_mask.any():
            id_logits = logits[id_mask]
            id_labels = label[id_mask]
            loss_in = loss_fn(id_logits, id_labels)
        else:
            loss_in = torch.tensor(0., device=device)

        if ood_mask.any():
            ood_logits = logits[ood_mask]
            probs = torch.softmax(ood_logits, dim=1)
            uniform_target = torch.full_like(probs, 1. / logits.size(1))
            loss_oe = nn.KLDivLoss(reduction='batchmean')(probs.log(), uniform_target)


        loss = loss_in + lambda_oe * loss_oe
        loss_value = loss.item()

        if id_mask.any():
            acc_logger.log_batch(Y_hat[id_mask].cpu().numpy(), label[id_mask].cpu().numpy())

        train_loss += loss_value

        if (batch_idx + 1) % 20 == 0:
            print('batch {}, loss: {:.4f}, labels: {}, bag_size: {}'.format(
                batch_idx, loss_value, label.tolist(), data.size(0)))

        error = calculate_error(Y_hat[id_mask], label[id_mask]) if id_mask.any() else 0
        train_error += error

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    train_loss /= len(loader)
    train_error /= len(loader)

    print('Epoch: {}, train_loss: {:.4f}, train_error: {:.4f}'.format(epoch, train_loss, train_error))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print(f'class {i}: acc {acc}, correct {correct}/{count}')
        if writer:
            writer.add_scalar(f'train/class_{i}_acc', acc if acc is not None else 0, epoch)

    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch) 
        

def train_loop(epoch, model, loader, optimizer, n_classes, writer=None, loss_fn=None, lambda_oe=1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()

    acc_logger = Accuracy_Logger(n_classes=n_classes)
    train_loss = 0.
    train_error = 0.

    id_classes = list(range(7))   
    ood_classes = [7, 8]     

    bce_loss = nn.BCEWithLogitsLoss().to(device)  # for OOD head

    print(loss_fn) 
    print('\n')

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)

        logits, Y_prob, Y_hat, _, _, ood_score = model(data)  


        # mask
        id_mask = torch.isin(label, torch.tensor(id_classes, device=device))
        ood_mask = torch.isin(label, torch.tensor(ood_classes, device=device))

        loss_id = torch.tensor(0., device=device)
        loss_ood = torch.tensor(0., device=device)

      
        if id_mask.any():
            id_logits = logits[id_mask]
            id_labels = label[id_mask]
            loss_id = loss_fn(id_logits, id_labels)


        ood_labels = torch.zeros_like(ood_score.view(-1), dtype=torch.float, device=device)
        ood_labels[ood_mask] = 1.0
        loss_ood = bce_loss(ood_score.view(-1), ood_labels)


        loss = loss_id + lambda_oe * loss_ood
        loss_value = loss.item()

        if id_mask.any():
            acc_logger.log_batch(Y_hat[id_mask].cpu().numpy(), label[id_mask].cpu().numpy())

        train_loss += loss_value
        error = calculate_error(Y_hat[id_mask], label[id_mask]) if id_mask.any() else 0
        train_error += error

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if (batch_idx + 1) % 20 == 0:
            print('batch {}, loss: {:.4f}, loss_id: {:.4f}, loss_ood: {:.4f}, labels: {}, bag_size: {}'.format(
                batch_idx, loss_value, loss_id.item(), loss_ood.item(), label.tolist(), data.size(0)))

    train_loss /= len(loader)
    train_error /= len(loader)

    print('Epoch: {}, train_loss: {:.4f}, train_error: {:.4f}'.format(epoch, train_loss, train_error))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print(f'class {i}: acc {acc}, correct {correct}/{count}')
        if writer:
            writer.add_scalar(f'train/class_{i}_acc', acc if acc is not None else 0, epoch)

    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)



        
def train_loop_engergy(epoch, model, loader, optimizer, n_classes, writer=None, loss_fn=None, lambda_oe=0.5, m_out=-6.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()

    acc_logger = Accuracy_Logger(n_classes=n_classes)
    train_loss = 0.
    train_error = 0.

    id_classes = list(range(7))
    ood_classes = [7, 8]

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)

        logits, Y_prob, Y_hat, _, _ = model(data)

        # OOD Masking
        id_mask = torch.isin(label, torch.tensor(id_classes, device=device))
        ood_mask = torch.isin(label, torch.tensor(ood_classes, device=device))

        # Initialize losses
        loss_in = torch.tensor(0., device=device)
        loss_oe = torch.tensor(0., device=device)

        # ID class
        if id_mask.any():
            id_logits = logits[id_mask]
            id_labels = label[id_mask]
            loss_in = loss_fn(id_logits, id_labels)

        # OOD energy
        if ood_mask.any():
            ood_logits = logits[ood_mask]
            energy = -torch.logsumexp(ood_logits, dim=1)  # shape: (num_ood,)
            loss_oe = torch.mean(torch.relu(m_out - energy))  # hinge loss

        loss = loss_in + lambda_oe * loss_oe
        loss_value = loss.item()

        if id_mask.any():
            acc_logger.log_batch(Y_hat[id_mask].cpu().numpy(), label[id_mask].cpu().numpy())

        train_loss += loss_value

        if (batch_idx + 1) % 20 == 0:
            print('batch {}, loss: {:.4f}, labels: {}, bag_size: {}'.format(
                batch_idx, loss_value, label.tolist(), data.size(0)))

        error = calculate_error(Y_hat[id_mask], label[id_mask]) if id_mask.any() else 0
        train_error += error

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    train_loss /= len(loader)
    train_error /= len(loader)

    print('Epoch: {}, train_loss: {:.4f}, train_error: {:.4f}'.format(epoch, train_loss, train_error))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print(f'class {i}: acc {acc}, correct {correct}/{count}')
        if writer:
            writer.add_scalar(f'train/class_{i}_acc', acc if acc is not None else 0, epoch)

    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)



'''
def train_loop(epoch, model, loader, optimizer, n_classes=7, writer=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    train_loss = 0.
    train_error = 0.
    lambda_oe = 0.5

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)

        logits, _, Y_hat, _, _ = model(data)  # logits shape: [batch_size, 7]


        mask_ood = (label == 7)
        mask_in = ~mask_ood


        labels_in = label[mask_in]


        if mask_in.sum() > 0:
            loss_in = F.cross_entropy(logits[mask_in], labels_in)
        else:
            loss_in = torch.tensor(0.0, device=device)

  
        probs = F.softmax(logits, dim=1)
        uniform_dist = torch.full_like(probs, 1.0 / n_classes)

        if mask_ood.sum() > 0:
            probs_ood = probs[mask_ood]
            uniform_ood = uniform_dist[mask_ood]
            loss_oe = F.kl_div(probs_ood.log(), uniform_ood, reduction='batchmean')
        else:
            loss_oe = torch.tensor(0.0, device=device)

        loss = loss_in + lambda_oe * loss_oe


        if mask_in.sum() > 0:
            acc_logger.log(Y_hat[mask_in], labels_in)

        train_loss += loss.item()
        train_error += calculate_error(Y_hat[mask_in], labels_in) if mask_in.sum() > 0 else 0

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    train_loss /= len(loader)
    train_error /= len(loader)

    print(f'Epoch: {epoch}, train_loss: {train_loss:.4f}, train_error: {train_error:.4f}')
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print(f'class {i}: acc {acc}, correct {correct}/{count}')
        if writer:
            writer.add_scalar(f'train/class_{i}_acc', acc, epoch)

    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)
'''
''' 
def validate(cur, epoch, model, loader, n_classes, early_stopping = None, writer = None, loss_fn = None, results_dir=None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    # loader.dataset.update_mode(True)
    val_loss = 0.
    val_error = 0.
    
    prob = np.zeros((len(loader), n_classes))
    labels = np.zeros(len(loader))

    with torch.no_grad():
        for batch_idx, (data, label) in enumerate(loader):
            data, label = data.to(device, non_blocking=True), label.to(device, non_blocking=True)

            logits, Y_prob, Y_hat, _, _ = model(data)

            acc_logger.log(Y_hat, label)
            
            loss = loss_fn(logits, label)

            prob[batch_idx] = Y_prob.cpu().numpy()
            labels[batch_idx] = label.item()
            
            val_loss += loss.item()
            error = calculate_error(Y_hat, label)
            val_error += error
            

    val_error /= len(loader)
    val_loss /= len(loader)
    


    if n_classes == 2:
        auc = roc_auc_score(labels, prob[:, 1])
    
    else:
        #print(labels, prob)
        #print(prob.shape)

        auc = roc_auc_score(labels, prob, multi_class='ovr')#, labels=[0, 1, 2]
    
    
    if writer:
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/auc', auc, epoch)
        writer.add_scalar('val/error', val_error, epoch)

    print('\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}'.format(val_loss, val_error, auc))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))     

    if early_stopping:
        assert results_dir
        early_stopping(epoch, val_loss, model, ckpt_name = os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)))
        
        if early_stopping.early_stop:
            print("Early stopping")
            return True

    return False
'''

'''

def validate(cur, epoch, model, loader, n_classes, early_stopping=None, writer=None, loss_fn=None, results_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    acc_logger = Accuracy_Logger(n_classes=n_classes)

    val_loss = 0.
    val_error = 0.

    prob = np.zeros((len(loader), n_classes))
    labels = np.zeros(len(loader))
 
    id_classes = list(range(n_classes))

    with torch.no_grad():
        for batch_idx, (data, label) in enumerate(loader):
            data, label = data.to(device, non_blocking=True), label.to(device, non_blocking=True)

            logits, Y_prob, Y_hat, _, _ = model(data)

            label_int = int(label.item())

            prob[batch_idx] = Y_prob.cpu().numpy()
            labels[batch_idx] = label_int

            if label_int in id_classes:
                acc_logger.log(Y_hat, label)
                loss = loss_fn(logits, label)
                val_loss += loss.item()
                error = calculate_error(Y_hat, label)
                val_error += error
            else:
               
                continue

    num_id_samples = sum([1 for l in labels if l in id_classes])
    val_error /= max(num_id_samples, 1)
    val_loss /= max(num_id_samples, 1)


    id_mask = labels < n_classes
    labels_id = labels[id_mask]
    prob_id = prob[id_mask]

    if n_classes == 2:
        auc = roc_auc_score(labels_id, prob_id[:, 1])
    else:
        auc = roc_auc_score(labels_id, prob_id, multi_class='ovr')

    if writer:
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/auc', auc, epoch)
        writer.add_scalar('val/error', val_error, epoch)

    print('\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}'.format(val_loss, val_error, auc))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))

    if early_stopping:
        assert results_dir
        early_stopping(epoch, val_loss, model,
                       ckpt_name=os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)))

        if early_stopping.early_stop:
            print("Early stopping")
            return True

    return False


'''


def validate(cur, epoch, model, loader, n_classes, early_stopping=None, writer=None, loss_fn=None, results_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    acc_logger = Accuracy_Logger(n_classes=n_classes)

    val_loss = 0.
    val_error = 0.

    prob = np.zeros((len(loader), n_classes))
    labels = np.zeros(len(loader))

    id_classes = list(range(n_classes))  # e.g., [0, 1, 2, 3, 4, 5, 6]

    with torch.no_grad():
        for batch_idx, (data, label) in enumerate(loader):
            data, label = data.to(device, non_blocking=True), label.to(device, non_blocking=True)

            logits, Y_prob, Y_hat, _, _,ood_score = model(data)

            label_int = int(label.item())
            prob[batch_idx] = Y_prob.cpu().numpy()
            labels[batch_idx] = label_int

            if label_int in id_classes:
                acc_logger.log(Y_hat, label)
                loss = loss_fn(logits, label)
                val_loss += loss.item()
                error = calculate_error(Y_hat, label)
                val_error += error
            else:
                continue  # skip OOD


    num_id_samples = sum([1 for l in labels if l in id_classes])
    val_loss /= max(num_id_samples, 1)
    val_error /= max(num_id_samples, 1)


    id_mask = labels < n_classes
    labels_id = labels[id_mask]
    prob_id = prob[id_mask]

    try:
        binary_labels = label_binarize(labels_id, classes=list(range(n_classes)))  # (N, C)
        aucs = []
        for class_idx in range(n_classes):
            if np.sum(binary_labels[:, class_idx]) > 0:
                auc_score = roc_auc_score(binary_labels[:, class_idx], prob_id[:, class_idx])
                aucs.append(auc_score)
            else:
                aucs.append(np.nan)
        auc = np.nanmean(aucs)
    except ValueError:
        auc = 0.0


    if writer:
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/auc', auc, epoch)
        writer.add_scalar('val/error', val_error, epoch)

    print('\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}'.format(val_loss, val_error, auc))
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))

    # === Early stopping ===
    if early_stopping:
        assert results_dir
        early_stopping(epoch, val_loss, model,
                       ckpt_name=os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)))
        if early_stopping.early_stop:
            print("Early stopping")
            return True

    return False








def validate_clam(cur, epoch, model, loader, n_classes, early_stopping = None, writer = None, loss_fn = None, results_dir = None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    inst_logger = Accuracy_Logger(n_classes=n_classes)
    val_loss = 0.
    val_error = 0.

    val_inst_loss = 0.
    val_inst_acc = 0.
    inst_count=0
    
    prob = np.zeros((len(loader), n_classes))
    labels = np.zeros(len(loader))
    sample_size = model.k_sample
    with torch.no_grad():
        for batch_idx, (data, label) in enumerate(loader):
            data, label = data.to(device), label.to(device)      
            logits, Y_prob, Y_hat, _, instance_dict = model(data, label=label, instance_eval=True)
            acc_logger.log(Y_hat, label)
            
            loss = loss_fn(logits, label)

            val_loss += loss.item()

            instance_loss = instance_dict['instance_loss']
            
            inst_count+=1
            instance_loss_value = instance_loss.item()
            val_inst_loss += instance_loss_value

            inst_preds = instance_dict['inst_preds']
            inst_labels = instance_dict['inst_labels']
            inst_logger.log_batch(inst_preds, inst_labels)

            prob[batch_idx] = Y_prob.cpu().numpy()
            labels[batch_idx] = label.item()
            
            error = calculate_error(Y_hat, label)
            val_error += error

    val_error /= len(loader)
    val_loss /= len(loader)

    if n_classes == 2:
        auc = roc_auc_score(labels, prob[:, 1])
        aucs = []
    else:
        aucs = []
        binary_labels = label_binarize(labels, classes=[i for i in range(n_classes)])
        for class_idx in range(n_classes):
            if class_idx in labels:
                fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], prob[:, class_idx])
                aucs.append(calc_auc(fpr, tpr))
            else:
                aucs.append(float('nan'))

        auc = np.nanmean(np.array(aucs))

    print('\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}'.format(val_loss, val_error, auc))
    if inst_count > 0:
        val_inst_loss /= inst_count
        for i in range(2):
            acc, correct, count = inst_logger.get_summary(i)
            print('class {} clustering acc {}: correct {}/{}'.format(i, acc, correct, count))
    
    if writer:
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/auc', auc, epoch)
        writer.add_scalar('val/error', val_error, epoch)
        writer.add_scalar('val/inst_loss', val_inst_loss, epoch)


    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
        
        if writer and acc is not None:
            writer.add_scalar('val/class_{}_acc'.format(i), acc, epoch)
     

    if early_stopping:
        assert results_dir
        early_stopping(epoch, val_loss, model, ckpt_name = os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)))
        
        if early_stopping.early_stop:
            print("Early stopping")
            return True

    return False

def summary(model, loader, n_classes):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    model.eval()
    test_loss = 0.
    test_error = 0.

    all_probs = np.zeros((len(loader), n_classes))
    all_labels = np.zeros(len(loader))
    all_max = np.zeros(len(loader))

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_ids.iloc[batch_idx]
        with torch.no_grad():
            logits, Y_prob, Y_hat, _, _ = model(data)

        acc_logger.log(Y_hat, label)
        probs = Y_prob.cpu().numpy()
        all_probs[batch_idx] = probs
        all_labels[batch_idx] = label.item()
        
        error = calculate_error(Y_hat, label)
        test_error += error
        
        max_now = np.argmax(probs)
        all_max[batch_idx] = max_now
        
        patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'prob': probs, 'label': label.item(), 'Pred': max_now}})

    test_error /= len(loader)

    if n_classes == 2:
    
        try:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        except ValueError:
            auc = 0
            
        
        
        aucs = []
    else:
        aucs = []
        binary_labels = label_binarize(all_labels, classes=[i for i in range(n_classes)])
        for class_idx in range(n_classes):
            if class_idx in all_labels:
                fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
                aucs.append(calc_auc(fpr, tpr))
            else:
                aucs.append(float('nan'))

        auc = np.nanmean(np.array(aucs))

    c=confusion_matrix(all_labels, all_max)
    
    print(c)
    print('Acc',accuracy_score(all_labels, all_max))


    print('prec weighted',precision_score(all_labels, all_max, average='macro', zero_division=1))
    print('recall weighted',recall_score(all_labels, all_max, average='macro', zero_division=1)) 
    print('f1 weighted',f1_score(all_labels, all_max, average='macro', zero_division=1))



    return patient_results, test_error, auc, acc_logger
   
   
def summary_d(model, loader, n_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    model.eval()
    test_error = 0.

    all_probs = []
    all_labels = []
    all_max = []

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_ids.iloc[batch_idx]

        with torch.no_grad():
            logits, Y_prob, Y_hat, _, _,ood_scores = model(data)

        label_int = int(label.item())
        if label_int >= n_classes or label_int < 0:
            continue  

        acc_logger.log(Y_hat, label)

        probs = Y_prob.cpu().squeeze().numpy()  # (n_classes,)
        all_probs.append(probs)
        all_labels.append(label_int)

        max_now = np.argmax(probs)
        all_max.append(max_now)

        patient_results[slide_id] = {
            'slide_id': np.array(slide_id),
            'prob': probs,
            'label': label_int,
            'Pred': max_now
        }

        error = calculate_error(Y_hat, label)
        test_error += error

    all_probs = np.array(all_probs)  
    all_labels = np.array(all_labels) 
    all_max = np.array(all_max) 

    num_samples = len(all_labels)
    if num_samples == 0:
        print("No in-distribution (ID) samples in validation/test set.")
        return patient_results, 1.0, 0.0, acc_logger

    test_error /= num_samples


    if n_classes == 2:
        try:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        except ValueError:
            auc = 0.0
        aucs = []
    else:
        aucs = []
        binary_labels = label_binarize(all_labels, classes=[i for i in range(n_classes)])
        for class_idx in range(n_classes):
            if np.sum(binary_labels[:, class_idx]) > 0:  
                try:
                    fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
                    aucs.append(calc_auc(fpr, tpr))
                except ValueError:
                    aucs.append(float('nan'))
            else:
                aucs.append(float('nan'))
        auc = np.nanmean(aucs)

    
    c = confusion_matrix(all_labels, all_max)
    print(c)
    print('Acc', accuracy_score(all_labels, all_max))
    print('prec macro', precision_score(all_labels, all_max, average='macro', zero_division=1))
    print('recall macro', recall_score(all_labels, all_max, average='macro', zero_division=1))
    print('f1 macro', f1_score(all_labels, all_max, average='macro', zero_division=1))

    return patient_results, test_error, auc, acc_logger

def summary_oe(model, loader, n_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    merged_class_id = 7
    print("Merged OOD class index:", merged_class_id)
    reduced_n_classes = merged_class_id + 1 

    acc_logger = Accuracy_Logger(n_classes=reduced_n_classes)
    model.eval()
    test_error = 0.

    all_probs = []
    all_labels = []
    all_max = []

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_ids.iloc[batch_idx]

        label_int = int(label.item())
        if label_int >= merged_class_id:
            #print(label_int)
            label_int = merged_class_id
            #print(label_int)

        with torch.no_grad():
            logits, Y_prob, Y_hat, _, _ = model(data)

        probs = Y_prob.cpu().squeeze().numpy()  # shape (7,)
        max_prob = np.max(probs)
        max_idx = np.argmax(probs)


        if max_prob < 0.2:
            pred_class = merged_class_id
        else:
            pred_class = max_idx if max_idx < merged_class_id else merged_class_id


        acc_logger.log(torch.tensor([pred_class]), torch.tensor([label_int]))

        all_probs.append(probs)         # shape (7,)
        all_labels.append(label_int)    # true label (0~6 or 8)
        all_max.append(pred_class)      # predicted label (0~6 or 8)

        patient_results[slide_id] = {
            'slide_id': np.array(slide_id),
            'prob': probs,
            'label': label_int,
            'Pred': pred_class
        }

        error = calculate_error(torch.tensor([pred_class]), torch.tensor([label_int]))
        test_error += error


    all_probs = np.array(all_probs)         # shape (N, 7)
    all_labels = np.array(all_labels)       # shape (N,)
    all_max = np.array(all_max)             # shape (N,)

    num_samples = len(all_labels)
    if num_samples == 0:
        print("No in-distribution samples.")
        return patient_results, 1.0, 0.0, acc_logger

    test_error /= num_samples


    all_probs_extended = np.zeros((all_probs.shape[0], reduced_n_classes))  # shape (N, 8)
    all_probs_extended[:, :n_classes] = all_probs 


    for i, pred in enumerate(all_max):
        if pred == merged_class_id:
            all_probs_extended[i, :] = 0
            all_probs_extended[i, merged_class_id] = 1

    # === AUC Calculation ===
    if reduced_n_classes == 2:
        try:
            auc = roc_auc_score(all_labels, all_probs_extended[:, 1])
        except ValueError:
            auc = 0.0
    else:
        aucs = []
        binary_labels = label_binarize(all_labels, classes=list(range(reduced_n_classes)))
        for class_idx in range(reduced_n_classes):
            if np.sum(binary_labels[:, class_idx]) > 0:
                try:
                    fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs_extended[:, class_idx])
                    aucs.append(calc_auc(fpr, tpr))
                except ValueError:
                    aucs.append(float('nan'))
            else:
                aucs.append(float('nan'))
        auc = np.nanmean(aucs)


    print('\n--- Classification Evaluation ---')
    c = confusion_matrix(all_labels, all_max, labels=list(range(reduced_n_classes)))
    print(c)
    print('Accuracy:', accuracy_score(all_labels, all_max))
    print('Precision (macro):', precision_score(all_labels, all_max, average='macro', zero_division=1))
    print('Recall (macro):', recall_score(all_labels, all_max, average='macro', zero_division=1))
    print('F1 Score (macro):', f1_score(all_labels, all_max, average='macro', zero_division=1))

    return patient_results, test_error, auc, acc_logger
    
    
def summary_ood(model, loader, n_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    merged_class_id = 7
    print("Merged OOD class index:", merged_class_id)
    reduced_n_classes = merged_class_id + 1 

    acc_logger = Accuracy_Logger(n_classes=reduced_n_classes)
    model.eval()
    test_error = 0.
 
    all_probs = []
    all_labels = []
    all_max = []

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}


    ood_threshold = 0.5

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_ids.iloc[batch_idx]

        label_int = int(label.item())
        if label_int >= merged_class_id:
            label_int = merged_class_id

        with torch.no_grad():

            #id_logits, id_probs, id_preds, ood_score, _ = model(data)
            id_logits, id_probs, id_preds, _, _,ood_score = model(data)

        ood_score_val = torch.sigmoid(ood_score).item() if ood_score.dim() == 0 else torch.sigmoid(ood_score.squeeze()).item()
        #ood_score_val = ood_score.item() if ood_score.dim() == 0 else ood_score.squeeze().item()

        if ood_score_val > ood_threshold:

            probs = np.zeros(reduced_n_classes)
            probs[merged_class_id] = 1.0
            pred_class = merged_class_id

        else:
            id_prob = id_probs.cpu().numpy().flatten()  # shape (n_classes,)
            probs = np.zeros(reduced_n_classes)
            probs[:n_classes] = id_prob
            max_idx = np.argmax(id_prob)
            pred_class = max_idx if max_idx < merged_class_id else merged_class_id



        acc_logger.log(torch.tensor([pred_class]), torch.tensor([label_int]))

        all_probs.append(probs)        
        all_labels.append(label_int)   
        all_max.append(pred_class)      

        patient_results[slide_id] = {
            'slide_id': np.array(slide_id),
            'prob': probs,
            'label': label_int,
            'Pred': pred_class,
            'ood_score': ood_score_val
        }

        error = calculate_error(torch.tensor([pred_class]), torch.tensor([label_int]))
        test_error += error

    all_probs = np.array(all_probs)         # shape (N, 8)
    all_labels = np.array(all_labels)       # shape (N,)
    all_max = np.array(all_max)             # shape (N,)

    num_samples = len(all_labels)
    if num_samples == 0:
        print("No samples in the dataset.")
        return patient_results, 1.0, 0.0, acc_logger

    test_error /= num_samples

    if reduced_n_classes == 2:
        try:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        except ValueError:
            auc = 0.0
    else:
        aucs = []
        binary_labels = label_binarize(all_labels, classes=list(range(reduced_n_classes)))
        for class_idx in range(reduced_n_classes):
            if np.sum(binary_labels[:, class_idx]) > 0:
                try:
                    fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
                    aucs.append(calc_auc(fpr, tpr))
                except ValueError:
                    aucs.append(float('nan'))
            else:
                aucs.append(float('nan'))
        auc = np.nanmean(aucs)

    print('\n--- Classification Evaluation ---')
    c = confusion_matrix(all_labels, all_max, labels=list(range(reduced_n_classes)))
    print(c)
    print('Accuracy:', accuracy_score(all_labels, all_max))
    print('Precision (macro):', precision_score(all_labels, all_max, average='macro', zero_division=1))
    print('Recall (macro):', recall_score(all_labels, all_max, average='macro', zero_division=1))
    print('F1 Score (macro):', f1_score(all_labels, all_max, average='macro', zero_division=1))

    return patient_results, test_error, auc, acc_logger
    


def summary_maj_with_ood(model, model_2, model_3, loader, n_classes, ood_threshold=0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    model_2.eval()
    model_3.eval()

    merged_class_id = 7  
    reduced_n_classes = merged_class_id + 1

    acc_logger = Accuracy_Logger(n_classes=reduced_n_classes)

    all_probs = []
    all_labels = []
    all_preds = []

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_ids.iloc[batch_idx]

        label_int = int(label.item())
        label_int = merged_class_id if label_int >= merged_class_id else label_int

        with torch.no_grad():
         
            _, prob_1, _, _, _, ood_score_1 = model(data)
            _, prob_2, _, _, _, ood_score_2 = model_2(data)
            _, prob_3, _, _, _, ood_score_3 = model_3(data)


        ood_score_avg = (ood_score_1.item() + ood_score_2.item() + ood_score_3.item()) / 3

      
        if ood_score_avg > ood_threshold:
            probs = np.zeros(reduced_n_classes)
            probs[merged_class_id] = 1.0
            pred_class = merged_class_id
        else:
            avg_probs = ((prob_1 + prob_2 + prob_3) / 3).cpu().numpy().flatten()
            probs = np.zeros(reduced_n_classes)
            probs[:n_classes] = avg_probs
            pred_class = np.argmax(avg_probs)
            pred_class = pred_class if pred_class < merged_class_id else merged_class_id

     
        acc_logger.log(torch.tensor([pred_class]), torch.tensor([label_int]))
        all_probs.append(probs)
        all_labels.append(label_int)
        all_preds.append(pred_class)

        patient_results[slide_id] = {
            'slide_id': np.array(slide_id),
            'prob': probs,
            'label': label_int,
            'Pred': pred_class,
            'ood_scores': [
                ood_score_1.item(), ood_score_2.item(), ood_score_3.item(), ood_score_avg
            ]
        }

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)

    test_error = np.mean(all_preds != all_labels)
    auc = float('nan') 
    if len(all_labels) > 0:
        binary_labels = label_binarize(all_labels, classes=list(range(reduced_n_classes)))
        aucs = []
        for class_idx in range(reduced_n_classes):
            if np.sum(binary_labels[:, class_idx]) > 0:
                try:
                    fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
                    aucs.append(calc_auc(fpr, tpr))
                except ValueError:
                    aucs.append(float('nan'))
            else:
                aucs.append(float('nan'))
        auc = np.nanmean(aucs)


    print("\n--- Classification Evaluation ---")
    print("Confusion matrix:\n", confusion_matrix(all_labels, all_preds, labels=list(range(reduced_n_classes))))
    print("Accuracy:", accuracy_score(all_labels, all_preds))
    print("Precision (macro):", precision_score(all_labels, all_preds, average='macro', zero_division=1))
    print("Recall (macro):", recall_score(all_labels, all_preds, average='macro', zero_division=1))
    print("F1 Score (macro):", f1_score(all_labels, all_preds, average='macro', zero_division=1))

    return patient_results, test_error, auc, acc_logger
    
    
    
   
def summary_ood_energy(model, loader, n_classes,thre,
                temperature=0.5, energy_threshold=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    merged_class_id = 7
    print("Merged OOD class index:", merged_class_id)
    reduced_n_classes = merged_class_id + 1

    acc_logger = Accuracy_Logger(n_classes=reduced_n_classes)
    model.eval()
    test_error = 0.

    all_probs = []
    all_labels = []
    all_max = []
    all_energy = []

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_ids.iloc[batch_idx]

        label_int = int(label.item())
        if label_int >= merged_class_id:
            label_int = merged_class_id

        with torch.no_grad():
            logits, Y_prob, Y_hat, _, _ = model(data)

        scaled_logits = logits / temperature
        energy_score = -temperature * torch.logsumexp(scaled_logits, dim=1).item()
        all_energy.append(energy_score)

        probs = Y_prob.cpu().squeeze().numpy()
        pred_class = np.argmax(probs)

        
        if energy_score > energy_threshold:
            pred_class = merged_class_id 
        else:
            
            if pred_class >= merged_class_id:
                pred_class = merged_class_id

        acc_logger.log(torch.tensor([pred_class]), torch.tensor([label_int]))

        all_probs.append(probs)
        all_labels.append(label_int)
        all_max.append(pred_class)

        patient_results[slide_id] = {
            'slide_id': np.array(slide_id),
            'prob': probs,
            'label': label_int,
            'Pred': pred_class,
            'energy': energy_score
        }

        error = calculate_error(torch.tensor([pred_class]), torch.tensor([label_int]))
        test_error += error

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_max = np.array(all_max)
    all_energy = np.array(all_energy)

    test_error /= len(all_labels)

    all_probs_extended = np.zeros((all_probs.shape[0], reduced_n_classes))
    all_probs_extended[:, :n_classes] = all_probs
    for i, pred in enumerate(all_max):
        if pred == merged_class_id:
            all_probs_extended[i, :] = 0
            all_probs_extended[i, merged_class_id] = 1

    if reduced_n_classes == 2:
        try:
            auc = roc_auc_score(all_labels, all_probs_extended[:, 1])
        except ValueError:
            auc = 0.0
    else:
        aucs = []
        binary_labels = label_binarize(all_labels, classes=list(range(reduced_n_classes)))
        for class_idx in range(reduced_n_classes):
            if np.sum(binary_labels[:, class_idx]) > 0:
                try:
                    fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs_extended[:, class_idx])
                    aucs.append(calc_auc(fpr, tpr))
                except ValueError:
                    aucs.append(float('nan'))
            else:
                aucs.append(float('nan'))
        auc = np.nanmean(aucs)

    print('\n--- Classification Evaluation ---')
    c = confusion_matrix(all_labels, all_max, labels=list(range(reduced_n_classes)))
    print(c)
    print('Accuracy:', accuracy_score(all_labels, all_max))
    print('Precision (macro):', precision_score(all_labels, all_max, average='macro', zero_division=1))
    print('Recall (macro):', recall_score(all_labels, all_max, average='macro', zero_division=1))
    print('F1 Score (macro):', f1_score(all_labels, all_max, average='macro', zero_division=1))

    # === Energy Plot ===
    id_energy = all_energy[all_labels < merged_class_id]
    ood_energy = all_energy[all_labels == merged_class_id]

    os.makedirs("/data/zhengke/error/code/classifier/energy/", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(id_energy, bins=50, alpha=0.7, label='ID', color='skyblue')
    plt.hist(ood_energy, bins=50, alpha=0.7, label='OOD', color='salmon')
    #plt.axvline(x=energy_threshold, color='black', linestyle='--', label=f'Threshold={energy_threshold}')
    plt.xlabel("Energy Score")
    plt.ylabel("Count")
    plt.title("Energy Score Distribution: ID vs OOD")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"/data/zhengke/error/code/classifier/energy/x_.png") #{iter_i}

    return patient_results, test_error, auc, acc_logger
   
   
   
'''
def summary_ood(model, loader, n_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acc_logger = Accuracy_Logger(n_classes=9)
    model.eval()
    test_loss = 0.
    test_error = 0.

    all_probs = np.zeros((len(loader), n_classes))
    all_labels = np.zeros(len(loader))
    all_max = np.zeros(len(loader))
    all_max_probs = np.zeros(len(loader)) 

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_ids.iloc[batch_idx]

        with torch.no_grad():
            logits, Y_prob, Y_hat, _, _ = model(data)

        acc_logger.log(Y_hat, label)

        probs = Y_prob.cpu().numpy()
        all_probs[batch_idx] = probs
        all_labels[batch_idx] = label.item()

        max_prob = np.max(probs)
        max_class = np.argmax(probs)
        all_max[batch_idx] = max_class
        all_max_probs[batch_idx] = max_prob

        error = calculate_error(Y_hat, label)
        test_error += error

        patient_results[slide_id] = {
            'slide_id': np.array(slide_id),
            'prob': probs,
            'label': label.item(),
            'Pred': max_class,
            'max_prob': max_prob
        }

    test_error /= len(loader)

    # Classification AUC
    if n_classes == 2:
        try:
            cls_auc = roc_auc_score(all_labels, all_probs[:, 1])
        except ValueError:
            cls_auc = 0.0
    else:
        aucs = []
        binary_labels = label_binarize(all_labels, classes=list(range(n_classes)))
        for class_idx in range(n_classes):
            if class_idx in all_labels:
                fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
                aucs.append(calc_auc(fpr, tpr))
            else:
                aucs.append(np.nan)
        cls_auc = np.nanmean(aucs)

    # OOD Detection: define ID (labels < 7), OOD (labels >= 7)
    is_ID = np.array([1 if l < 7 else 0 for l in all_labels])  # 1=ID, 0=OOD
    fpr_ood, tpr_ood, thresholds_ood = roc_curve(is_ID, all_max_probs)
    auroc_ood = calc_auc(fpr_ood, tpr_ood)

    # FPR@95%TPR
    target_tpr = 0.95
    try:
        idx = np.where(tpr_ood >= target_tpr)[0][0]
        best_threshold = thresholds_ood[idx]
        fpr_at_95tpr = fpr_ood[idx]
    except IndexError:
        best_threshold = None
        fpr_at_95tpr = None

    print("\n--- OOD Detection Evaluation (using max softmax prob) ---")
    print(f"AUROC (OOD vs ID): {auroc_ood:.4f}")
    if best_threshold is not None:
        print(f"Best threshold @ 95% TPR: {best_threshold:.4f}")
        print(f"FPR @ 95% TPR: {fpr_at_95tpr:.4f}")
    else:
        print("95% TPR threshold not found (TPR never reaches 0.95)")

    print('\n--- Classification Evaluation ---')
    c = confusion_matrix(all_labels, all_max)
    print(c)
    print('Accuracy:', accuracy_score(all_labels, all_max))
    print('Precision (macro):', precision_score(all_labels, all_max, average='macro', zero_division=1))
    print('Recall (macro):', recall_score(all_labels, all_max, average='macro', zero_division=1))
    print('F1 Score (macro):', f1_score(all_labels, all_max, average='macro', zero_division=1))

    return patient_results, test_error, cls_auc, acc_logger
'''

    

def summary_maj(model,model_2,model_3, loader, n_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    
    # Set models to evaluation mode
    model.eval()
    model_2.eval()
    model_3.eval()

    test_loss = 0.
    test_error = 0.

    all_probs = np.zeros((len(loader), n_classes))
    all_labels = np.zeros(len(loader))
    all_max = np.zeros(len(loader))

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_ids.iloc[batch_idx]
        
        # Get predictions from all three models
        with torch.no_grad():
            logits_1, Y_prob_1, Y_hat_1, _, _ = model(data)
            logits_2, Y_prob_2, Y_hat_2, _, _ = model_2(data)
            logits_3, Y_prob_3, Y_hat_3, _, _ = model_3(data)

        # Aggregate probabilities by averaging (soft voting)
        avg_probs = (Y_prob_1 + Y_prob_2 + Y_prob_3) / 3
        avg_preds = np.argmax(avg_probs.cpu().numpy(), axis=1)

        # Log accuracy
        acc_logger.log(avg_preds, label)

        # Store probabilities and labels
        all_probs[batch_idx] = avg_probs.cpu().numpy()
        all_labels[batch_idx] = label.item()

        # Calculate error using the predicted labels (Y_hat) from each model
        error_1 = calculate_error(Y_hat_1, label)
        error_2 = calculate_error(Y_hat_2, label)
        error_3 = calculate_error(Y_hat_3, label)
        
        # Average the errors from all three models
        error = (error_1 + error_2 + error_3) / 3
        test_error += error

        max_now = np.argmax(avg_probs.cpu().numpy(), axis=1)
        all_max[batch_idx] = max_now

        patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'prob': avg_probs.cpu().numpy(), 'label': label.item(), 'Pred': max_now[0]}})

    if len(loader) == 0:
    
        test_error /= len(loader)+1
    else:
        test_error /= len(loader)

    # Calculate AUC score
    if n_classes == 2:
        try:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        except ValueError:
            auc = 0
    else:
        aucs = []
        binary_labels = label_binarize(all_labels, classes=[i for i in range(n_classes)])
        for class_idx in range(n_classes):
            if class_idx in all_labels:
                fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
                aucs.append(calc_auc(fpr, tpr))
            else:
                aucs.append(float('nan'))

        auc = np.nanmean(np.array(aucs))

    # Confusion matrix and other metrics
    c = confusion_matrix(all_labels, all_max)
    print(c)
    print('Acc:', accuracy_score(all_labels, all_max))
    print('Prec weighted:', precision_score(all_labels, all_max, average='macro', zero_division=1))
    print('Recall weighted:', recall_score(all_labels, all_max, average='macro', zero_division=1)) 
    print('F1 weighted:', f1_score(all_labels, all_max, average='macro', zero_division=1))

    return patient_results, test_error, auc, acc_logger
    
from scipy.stats import mode

def summary_vote(model, model_2, model_3, loader, n_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    
    # Set models to evaluation mode
    model.eval()
    model_2.eval()
    model_3.eval()

    test_loss = 0.
    test_error = 0.

    all_probs = np.zeros((len(loader), n_classes))
    all_labels = np.zeros(len(loader))
    all_max = np.zeros(len(loader))

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data, label) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_ids.iloc[batch_idx]
        
        # Get predictions from all three models
        with torch.no_grad():
            logits_1, Y_prob_1, Y_hat_1, _, _ = model(data)
            logits_2, Y_prob_2, Y_hat_2, _, _ = model_2(data)
            logits_3, Y_prob_3, Y_hat_3, _, _ = model_3(data)

        # Majority voting for final prediction
        all_predictions = np.stack([Y_hat_1.cpu().numpy(), Y_hat_2.cpu().numpy(), Y_hat_3.cpu().numpy()])
        majority_vote, _ = mode(all_predictions, axis=0)
        
        # The majority voted label for the sample
        final_pred = majority_vote[0]

        # Log accuracy using the final predicted class
        acc_logger.log(final_pred, label)

        # Averaging probabilities for AUC calculation
        all_probs[batch_idx] = ((Y_prob_1 + Y_prob_2 + Y_prob_3) / 3).cpu().numpy()  # Move to CPU first

        all_labels[batch_idx] = label.item()

        # Calculate error using the predicted labels (Y_hat) from each model
        error_1 = calculate_error(Y_hat_1, label)
        error_2 = calculate_error(Y_hat_2, label)
        error_3 = calculate_error(Y_hat_3, label)
        
        # Average the errors from all three models
        error = (error_1 + error_2 + error_3) / 3
        test_error += error

        # Store the final prediction
        all_max[batch_idx] = final_pred

        # Store results for each slide
        patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'prob': all_probs[batch_idx], 'label': label.item(), 'Pred': final_pred}})

    test_error /= len(loader)

    # Calculate AUC score
    if n_classes == 2:
        try:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        except ValueError:
            auc = 0
    else:
        aucs = []
        binary_labels = label_binarize(all_labels, classes=[i for i in range(n_classes)])
        for class_idx in range(n_classes):
            if class_idx in all_labels:
                fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
                aucs.append(calc_auc(fpr, tpr))
            else:
                aucs.append(float('nan'))

        auc = np.nanmean(np.array(aucs))

    # Confusion matrix and other metrics
    c = confusion_matrix(all_labels, all_max)
    print(c)
    print('Acc:', accuracy_score(all_labels, all_max))
    print('Prec weighted:', precision_score(all_labels, all_max, average='macro', zero_division=1))
    print('Recall weighted:', recall_score(all_labels, all_max, average='macro', zero_division=1)) 
    print('F1 weighted:', f1_score(all_labels, all_max, average='macro', zero_division=1))

    return patient_results, test_error, auc, acc_logger

    