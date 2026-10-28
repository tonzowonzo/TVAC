# Labels

`hdf5_tags.csv.gz` has one row per LILA track: `clip`, `track` (the track's index in the clip's metadata) and
`label_hdf5`, Cacophony's own human tags read from the raw HDF5 files and mapped to TVAC's classes by
`tvac.data.classes.track_class`. The LILA metadata collapses hierarchical tags ("bird/kiwi" becomes "bird"); these
keep them. `label_hdf5` is empty for the 23 tracks with no matching HDF5 track or no single class.

It was written by `scripts/build_tracks.py --hdf5-labels --write-tag-file labels/hdf5_tags.csv.gz`.
`--tag-file labels/hdf5_tags.csv.gz` reads it back, so the track table needs only the LILA metadata, not the HDF5
files.

**Licence.** The tags are data from The Cacophony Project's
[New Zealand Wildlife Thermal Imaging](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/) on LILA
BC, published under the [Community Data License Agreement – Permissive 1.0](https://cdla.dev/permissive-1-0/). This
file is changed from them as described above, and is not covered by TVAC's MIT licence.
