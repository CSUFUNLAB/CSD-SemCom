# Data preparation

Images are obtained separately; this repository includes pair assignments, data splits and a donor list. Do not change the saved train/validation/test assignments to make a run easier or to select a favorable result.

## Waterbirds

Download the official Waterbirds data from the [GroupDRO authors' repository](https://github.com/kohpangwei/group_DRO). Download the separate CUB segmentation masks from the [CUB-200-2011 dataset page](https://www.vision.caltech.edu/datasets/cub_200_2011/).

Arrange the extracted files as follows, with `DATA_ROOT` passed to `--datasets`:

```text
DATA_ROOT/
  waterbird_complete95_forest2water2/
    metadata.csv
    001.Black_footed_Albatross/
      Black_Footed_Albatross_0001_796111.jpg
    ... other species folders ...
  CUB_200_2011_segmentations/
    segmentations/
      001.Black_footed_Albatross/
        Black_Footed_Albatross_0001_796111.png
      ... matching species folders ...
```

The species/file names above illustrate the layout; each image path must match its own `img_filename` entry in `metadata.csv`. For each such relative path, the mask must have the same relative path with `.png` replacing the image extension. Avoid an accidental extra extraction directory between `metadata.csv` and the species folders. Required metadata fields are image path, bird label `y`, place and split (`0/1/2` for train/validation/test). The standard splits contain 4,795/1,199/5,794 sources.

The paired loader preserves the source bird foreground and replaces the background with a split-local, same-label, opposite-place donor. The donor foreground is not separately removed. Pair construction uses label/place metadata and CUB masks. The loader raises an error if a mask is missing or a source has no same-label donor with the opposite place in its split.

## Oxford-Pets–DTD Breed37

Obtain the official Oxford-IIIT Pet [images and annotations](https://www.robots.ox.ac.uk/~vgg/data/pets/) and the [DTD images](https://www.robots.ox.ac.uk/~vgg/data/dtd/). Extract them to obtain:

```text
downloads/pets/images/Abyssinian_1.jpg
downloads/pets/annotations/trimaps/Abyssinian_1.png
downloads/dtd/images/banded/banded_0002.jpg
```

The pair manifests use a fixed directory layout. The staging helper maps official flat pet-image filenames and DTD class/filenames into that layout without changing labels, splits or pair assignments:

```bash
python scripts/stage_oxford.py --pet-images downloads/pets/images --trimaps downloads/pets/annotations/trimaps --dtd-images downloads/dtd/images --output /path/to/datasets --dry-run
python scripts/stage_oxford.py --pet-images downloads/pets/images --trimaps downloads/pets/annotations/trimaps --dtd-images downloads/dtd/images --output /path/to/datasets
```

The helper checks every required source first, copies files (it does not modify the sources), and refuses existing destination files. The resulting structure includes:

```text
DATA_ROOT/oxford_dtd/
  oxford_zenodo_8067751/
    train/<breed>/<source_id>.jpg
    val/<breed>/<source_id>.jpg
  oxford_official_annotations/annotations/trimaps/<source_id>.png
  dtd_r1.0.1_official/dtd/images/<texture_class>/<image>.jpg
```

The directory name `oxford_zenodo_8067751` is retained for manifest compatibility; the helper can use matching images from the official flat Oxford archive. Use the helper instead of guessing which pet belongs in `train` or `val`. The exact background path spelling is defined by the bundled manifests and created automatically.

The three immutable compressed manifests contain 2,938 training, 735 validation and 3,662 test sources. The model predicts 37 breeds; worst-group accuracy uses 74 breed-by-background-alignment groups. It is a controlled derivative of Oxford-Pets/DTD, not a standard dataset leaderboard. The core training configs omit the test manifest; the plan prepares a separate test override for post-training evaluation.

Prepared manifests replace only `${DATA_ROOT}` and retain the assignments. SHA256 checks protect the materialized files. Staging does not validate the pixel content against official checksums; retain the provider's download/checksum records when available.

## Other datasets

- **SyntheticShapes** uses the generator in [synthetic_shapes.py](../coupled_semantic_distortion/data/synthetic_shapes.py). It generates paired images on demand. The training, validation and test styles are determined by the recipe and seed.
- **CelebA** uses the WILDS loader. Install the extra dependency with `python -m pip install -r requirements-optional.txt` and provide the WILDS CelebA data in its expected directory under the dataset root. Automatic downloading is disabled. Pairs match BlondHair and vary the annotated Male attribute. The two images can differ in person, pose and lighting. Follow the provider's access and use terms.
- **ColoredMNIST** uses torchvision MNIST under the dataset root and constructs color assignments locally.
- **Oxford-Pets–DTD partial labels** use six seed-specific label assignments and an additional donor pool. The Oxford staging command reads the three full-label and six partial-label manifests together. Their combined layout has 18,836 destination files. The source split and pairing logic is available in [build_breed_pairs.py](../scripts/build_breed_pairs.py) and [build_pet_pairs.py](../scripts/build_pet_pairs.py). Use the supplied manifests for the fixed evaluation.
- **Waterbirds auxiliary studies** use six AFR split manifests and four seed-42 invalid-pair assignments. [The contamination utility](../scripts/contamination.py) builds assignments from the local data for other seeds.

The compressed JSON files describe experimental inputs. They contain no dataset images, predictions or test scores.
