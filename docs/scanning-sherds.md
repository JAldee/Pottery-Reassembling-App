# Scanning sherds for the 3D version

The 3D version reads one `.pcd` point cloud per sherd.

## What each file must contain

* **One whole sherd**: the outside face, the inside face and the broken
  edges between them. Most scanners see one side at a time: scan the sherd
  on one side, turn it over, scan again, and merge the two scans in the
  scanner's software (or in CloudCompare: *Tools > Registration > Align*,
  then *Edit > Merge*).
* **Only the sherd**: delete the turntable, the stand and any putty.
* **Millimetres.** All sherds at the same scale.
* **Colour** if the scanner records it (it helps on painted pots).
* **Dense enough**: about one point per millimetre or closer. The wall
  should be at least 4 to 5 points thick across the break.

Normals are not needed; the app computes its own.

## Saving as .pcd

* **CloudCompare** (free): open the scan, select it, *File > Save as*,
  choose *Point Cloud Library cloud (\*.pcd)*. If you have a mesh, first
  *Edit > Mesh > Sample points* (about one point per mm).
* **Open3D** (Python): `open3d.io.write_point_cloud("sherd_01.pcd", cloud)`.
* **PCL**: `pcl::io::savePCDFileBinary`.

Name the files however you like (`sherd_01.pcd`, `sherd_02.pcd`, ...) and
put them all in one folder. Files named `whole_pot.pcd` or
`reassembled.pcd` are skipped.

## Running

```
python -m potsherd solve path\to\scans --out output\my_scans
```

Look at `comparison.png`, and open `reassembled.pcd` in CloudCompare to
turn the result around. `report.json` lists, for each sherd, the radius
and wall thickness the app measured, and `axis_fit_deg`: by how much the
surface normals typically miss the symmetry axis it found. About 1 degree
or less is normal for a clean scan; several degrees means the scan is
noisy, or the sherd is not from a wheel-made round vessel.
