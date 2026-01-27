import pdb
import os
import pandas as pd
from datasets.dataset_generic import Generic_WSI_Classification_Dataset, Generic_MIL_Dataset, save_splits
import argparse
import numpy as np

parser = argparse.ArgumentParser(description='Creating splits for whole slide classification')
parser.add_argument('--label_frac', type=float, default= 1.0,
                    help='fraction of labels (default: 1)')
parser.add_argument('--seed', type=int, default=1,
                    help='random seed (default: 1)')
parser.add_argument('--k', type=int, default=5,
                    help='number of splits (default: 10)')
parser.add_argument('--task', type=str, choices=['task_1_tumor_vs_normal', 'task_2_tumor_subtyping'])
parser.add_argument('--val_frac', type=float, default= 0.1,
                    help='fraction of labels for validation (default: 0.1)')
parser.add_argument('--test_frac', type=float, default= 0.1,
                    help='fraction of labels for test (default: 0.1)')

args = parser.parse_args()

if args.task == 'task_1_tumor_vs_normal':
    args.n_classes=2
    dataset = Generic_WSI_Classification_Dataset(csv_path = 'dataset_csv/grade_mucinous_ade.csv',
                            shuffle = False, 
                            seed = args.seed, 
                            print_info = True,
                            #label_dict =  {'Not identified':0, 'Present':1},
                            #label_dict = {'Moderately differentiated':0, 'Poorly differentiated':1 },
                            #label_dict = {'pMMR':0, 'dMMR':1 },
                            label_dict = {'low':0, 'high':1 },
                            patient_strat=True,
                            ignore=[])

elif args.task == 'task_2_tumor_subtyping':
    args.n_classes = 9
    dataset = Generic_WSI_Classification_Dataset(csv_path = 'dataset_csv_cc/type_ade_50adenoma.csv', 
                            shuffle = False, 
                            seed = args.seed, 
                            print_info = True,

                            #label_dict = {'Adenocarcinoma NOS':0, 'Adenoma-like adenocarcinoma':1
                            #,'Micropapullary adenocarcinoma':2, 'Mucinous adenocarcinoma':3,'Serrated adenocarcinoma':4
                            #, 'Signet-ring cell carcinoma':5,'Undifferentiated carcinoma':6
                            #},
                            
                            label_dict = {'Adenocarcinoma NOS':0, 'Adenoma-like adenocarcinoma':1
                            ,'Micropapullary adenocarcinoma':2, 'Mucinous adenocarcinoma':3,'Serrated adenocarcinoma':4
                            , 'Signet-ring cell carcinoma':5,'Undifferentiated carcinoma':6, 'Adenoma':7, 'Normal':8
                            },        

                            #label_dict = {'Adenocarcinoma NOS':0, 'Adenoma-like adenocarcinoma':1
                            #,'Micropapullary adenocarcinoma':2, 'Mucinous adenocarcinoma':3,'Serrated adenocarcinoma':4
                            #, 'Signet-ring cell carcinoma':5,'Undifferentiated carcinoma':6, 'OOD':7
                            #},  
                                  
                            #label_dict = {'Hyperplastic polyps':0,'Inflammatory polyp':1
                            #,'Sessile serrated adenoma':2, 'Traditional serrated adenoma':3, 'Tubular adenoma':4
                            #,'Tubulovillous adenoma':5, 'Unclassified serrated adenoma':6, 'OOD':7
                            #},    

                            #label_dict = {'Adenocarcinoma NOS(low)':0, 'Adenocarcinoma NOS(high)':1, 'Adenoma-like adenocarcinoma':2, 'Hyperplastic polyps':3, 'Inflammatory polyp':4
                            #,'Micropapullary adenocarcinoma':5,'Mucinous adenocarcinoma(high)':6,'Mucinous adenocarcinoma(low)':7
                            #, 'Normal':8,'Serrated adenocarcinoma(high)':9, 'Serrated adenocarcinoma(low)':10, 'Sessile serrated adenoma(high)':11,'Sessile serrated adenoma(low)':12
                            #, 'Signet-ring cell carcinoma':13, 'Traditional serrated adenoma(high)':14, 'Traditional serrated adenoma(low)':15
                            #,'Tubular adenoma(high)':16,'Tubular adenoma(low)':17, 'Tubulovillous adenoma(high)':18, 'Tubulovillous adenoma(low)':19, 'Unclassified serrated adenoma':20
                            #,'Undifferentiated carcinoma':21
                            #},                      
                        
                            #label_dict = {'Normal':0, 'Adenoma':1, 'Adenocarcinoma':2 },
                            
                            
                            #label_dict = {'Hyperplastic polyps':0,'Inflammatory polyp':1
                            #,'Sessile serrated adenoma':2, 'Traditional serrated adenoma':3, 'Tubular adenoma':4
                            #,'Tubulovillous adenoma':5, 'Unclassified serrated adenoma':6, 'Adenocarcinoma':7, 'Normal':8
                            #}, 
                            
                            
                            #label_dict = {'Adenocarcinoma NOS':0, 'Adenoma-like adenocarcinoma':1,'Hyperplastic polyps':2,'Inflammatory polyp':3
                            #,'Micropapullary adenocarcinoma':4, 'Mucinous adenocarcinoma':5,'Normal':6, 'Serrated adenocarcinoma':7
                            #,'Sessile serrated adenoma':8, 'Signet-ring cell carcinoma':9,'Traditional serrated adenoma':10, 'Tubular adenoma':11
                            #,'Tubulovillous adenoma':12, 'Unclassified serrated adenoma':13,'Undifferentiated carcinoma':14
                            #}, 
                            
                            patient_strat= True,
                            patient_voting='maj',
                            ignore=[])

else:
    raise NotImplementedError

num_slides_cls = np.array([len(cls_ids) for cls_ids in dataset.patient_cls_ids])
val_num = np.round(num_slides_cls * args.val_frac).astype(int)
test_num = np.round(num_slides_cls * args.test_frac).astype(int)

if __name__ == '__main__':
    if args.label_frac > 0:
        label_fracs = [args.label_frac]
    else:
        label_fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
    
    for lf in label_fracs:
        split_dir = 'splits/'+ str(args.task) + '_{}'.format(int(lf * 100))
        os.makedirs(split_dir, exist_ok=True)
        dataset.create_splits(k = args.k, val_num = val_num, test_num = test_num, label_frac=lf)
        for i in range(args.k):
            dataset.set_splits()
            descriptor_df = dataset.test_split_gen(return_descriptor=True)
            splits = dataset.return_splits(from_id=True)
            save_splits(splits, ['train', 'val', 'test'], os.path.join(split_dir, 'splits_{}.csv'.format(i)))
            save_splits(splits, ['train', 'val', 'test'], os.path.join(split_dir, 'splits_{}_bool.csv'.format(i)), boolean_style=True)
            descriptor_df.to_csv(os.path.join(split_dir, 'splits_{}_descriptor.csv'.format(i)))



