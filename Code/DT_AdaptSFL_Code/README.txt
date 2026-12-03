DT-AdaptSFL experiment package

Environment
Python 3.10 or later
PyTorch and torchvision

Dataset preparation
1. python dataset_tools/download_cifar.py --root ./data
2. python dataset_tools/make_partitions.py --root ./data --output ./partitions --clients 20 --alpha 0.3
3. python dataset_tools/build_dataset_archive.py --root ./data --output ./CIFAR_10_100_Raw_Datasets.zip
4. Set --data-root to the directory containing the extracted CIFAR folders.

Model profiling
python scripts/profile_models.py --output profiles/profiles.json --device cpu

Run one task and one method
python scripts/run_experiment.py --tasks cifar10_noniid_vgg16 --methods DT-AdaptSFL --seeds 2026 --clients 20 --max-rounds 300 --data-root ./data --output-dir ./outputs

Run all configured tasks and methods
python scripts/run_experiment.py --data-root ./data --output-dir ./outputs

Plot accuracy against simulated end-to-end training time
python scripts/plot_results.py --log outputs/training_log.csv --task cifar10_noniid_vgg16 --output outputs/accuracy_time.pdf

Run software tests
python -m pytest tests

Output files
outputs/training_log.csv
outputs/time_to_target.csv
outputs/run_summary.json
profiles/profiles.json

The default configuration is stored in configs/default.json. Resource, network, DT, and convergence parameters can be changed in that file.
