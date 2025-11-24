from nilearn.datasets import fetch_abide_pcp
import os

# Define where to save the data
data_dir = './data'

# Create the directory if it doesn't exist
if not os.path.exists(data_dir):
    os.makedirs(data_dir)

print("--- Starting ABIDE-I dataset download ---")
print("This will download 10 subjects as a partial dataset.")

# Fetch 10 subjects from the preprocessed ABIDE-I dataset
# We are requesting the 'rois_cc200' derivative, which provides
# time-series data from 200 Regions of Interest (ROIs).
abide_data = fetch_abide_pcp(
    data_dir=data_dir,
    n_subjects=10,  # This is the "partial dataset" part
    pipeline='cpac',
    band_pass_filtering=True,
    global_signal_regression=False,
    derivatives=['rois_cc200']
)

print("--- Download complete ---")
print(f"Data saved in: {os.path.abspath(data_dir)}")
print("You can now run the training.")