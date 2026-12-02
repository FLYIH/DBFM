import os
import random
import numpy as np
import pandas as pd
import wfdb

### Read csv file and write the corresponding train / validation / testing file names to txt files
def generate(opt):
    for key in ('input_training_file', 'input_validation_file', 'input_testing_file', 'input_ecg_testing_file'):
        os.makedirs(os.path.dirname(opt[key]) or '.', exist_ok=True)
    csv =pd.read_csv(opt['dataset_dir']+'ptbxl_database.csv', index_col='ecg_id')
    train_fold = [1, 2, 3, 4, 5, 6, 7, 8]
    val_fold = [9]
    test_fold = [10]
    fold = np.array([f for f in csv.strat_fold])
    file_name = [opt['dataset_dir']+fn for fn in csv.filename_hr]

    train_file = [sig for i, sig in enumerate(file_name) if fold[i] in train_fold and "12722_hr" not in sig]
    val_file = [sig for i, sig in enumerate(file_name) if fold[i] in val_fold]
    test_file = [sig for i, sig in enumerate(file_name) if fold[i] in test_fold]
    

    with open(opt['input_training_file'], 'w', encoding='utf-8') as f:
        for i in range(len(train_file)):
            f.write(train_file[i]+'\n')
    with open(opt['input_validation_file'], 'w', encoding='utf-8') as f:
        for i in range(len(val_file)):
            f.write(val_file[i]+'\n')
    with open(opt['input_testing_file'], 'w', encoding='utf-8') as f:
        for i in range(len(test_file)):
            f.write(test_file[i]+'\n')

    # ecg
    records_file = os.path.join(opt['ecg_dataset_dir'], 'RECORDS')
    with open(records_file, 'r', encoding='utf-8') as f:
        folder_lines = [line.strip() for line in f if line.strip()]

    ecg_records = []

    for rel_folder in folder_lines:
        full_folder_path = os.path.join(opt['ecg_dataset_dir'], rel_folder)

        filenames = [f for f in os.listdir(full_folder_path) if f.endswith('.mat')]

        for fname in filenames:
            fname_no_ext = os.path.splitext(fname)[0] 
            full_file_path = os.path.join(full_folder_path, fname_no_ext) 
            # ecg_records.append(full_file_path)
            try:
                wfdb.rdsamp(full_file_path)
                ecg_records.append(full_file_path)
            except Exception as e:
                print(f"Skip invalid file: {full_file_path} | Reason: {e}")

    with open(opt['input_ecg_testing_file'], 'w', encoding='utf-8') as f:
        f.write('\n'.join(ecg_records))

if __name__ == '__main__':
    # python utils/generate_index.py  (run from the repo root)
    import yaml
    with open('config/base.yaml', 'r') as f:
        generate(yaml.safe_load(f)['train'])
    print('dataset_index/*.txt generated.')
