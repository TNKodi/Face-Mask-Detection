# Face Mask Detection

A practice project that classifies face mask use into three classes: **worn correctly**, **worn incorrectly** and **no mask**. The neural networks are written from scratch in PyTorch, without a pretrained model.

```mermaid
flowchart LR
    A[Photo] --> B[Resize to<br/>224 x 224]
    B --> C[3 convolution<br/>layers]
    C --> D[2 fully connected<br/>layers]
    D --> E[Mask, worn incorrectly<br/>or no mask]
```

## Dataset

[Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) from Kaggle: 853 images with labelled faces.

| Training | Validation | Test |
|---|---|---|
| 597 images | 127 images | 129 images |

## Result

| | Accuracy |
|---|---|
| **Best validation accuracy** (15 epochs) | **80.3%** |
| Always answering "worn correctly" | about 79% |

The model is only slightly better than always giving the most common answer, because most photos show a mask worn correctly. Accuracy alone is misleading on unbalanced data like this. The test set has not been scored yet.

### What I would improve next

- **Train on single faces.** Many photos show several people, but each photo gets only the label of the first person. The dataset includes a box for every face, so cropping the faces would give clean labels and more examples.
- **Balance the classes,** so that "worn incorrectly" and "no mask" count more during training.
- **Report precision and recall for each class,** not only accuracy.
- **Start from a pretrained network,** which usually works better on a small dataset.

## Files

| File | Purpose |
|---|---|
| `train_split.ipynb` | Splits the dataset into training, validation and test sets |
| `Model_train.ipynb` | **Main notebook:** trains the model above, and can label faces from a webcam |
| `model_tain.ipynb` | Experiment with a deeper network (7 convolution layers), with no saved results |
| `xml_xhecking.py` | Checks that every image has a label file, and shows a few examples |

## Run it

1. Install the packages:

   ```bash
   pip install torch torchvision opencv-python numpy matplotlib pillow tqdm jupyter
   ```

2. Download the dataset and put its `images` and `annotations` folders next to the notebooks.
3. Run `train_split.ipynb` to create the `dataset` folder.
4. Run `Model_train.ipynb` to train. It saves the best model as `best_mask_cnn.pth`, and the webcam cell uses that file. Press `q` to close the webcam window.

The trained model is not included in this repository.

## Author

[Thisuka Kodithuwakku](https://github.com/TNKodi)

Released under the [MIT License](LICENSE).
