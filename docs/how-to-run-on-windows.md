# How to run the app on Windows (step by step)

Every time the app is improved, get a fresh copy and run it again. It takes
about 10 minutes and always follows the same 6 steps. Type each command
exactly as shown, then press **Enter**. You can paste into Anaconda Prompt
with a right-click.

## Step 1: Accept the update on GitHub

When Claude finishes an improvement, it sends you a link to a **pull
request** (a proposed change). Until you merge it, the change is not part
of the app you download.

1. Open the pull request link.
2. Scroll to the bottom of the page.
3. Click the green **Merge pull request** button, then **Confirm merge**.
4. You should see a purple **Merged** label.

Open pull requests are also under the **Pull requests** tab of the
[repository page](https://github.com/JAldee/Pottery-Reassembling-App).
If there is nothing to merge, go to Step 2.

## Step 2: Download a fresh copy

1. In **File Explorer**, open your **Downloads** folder.
2. Delete the folder `Pottery-Reassembling-App-main` and the file
   `Pottery-Reassembling-App-main.zip`, if they are there.
3. On the [repository page](https://github.com/JAldee/Pottery-Reassembling-App),
   click the green **Code** button, then **Download ZIP**.
4. In Downloads, right-click `Pottery-Reassembling-App-main.zip`, choose
   **Extract All...**, then **Extract**.

Windows puts the app inside a folder with the same name, so it ends up
nested twice:

```
Downloads\Pottery-Reassembling-App-main\Pottery-Reassembling-App-main
```

The inner folder is the right one. It contains `potsherd`, `datasets` and
`requirements.txt`.

## Step 3: Open Anaconda Prompt and go to the app's folder

1. Click **Start** and type `Anaconda Prompt`, then open it. Do **not** use
   PowerShell or Command Prompt.
2. Go into the inner app folder (change `galen` if your user name differs):

```
cd C:\Users\galen\Downloads\Pottery-Reassembling-App-main\Pottery-Reassembling-App-main
```

To check, type `dir`: you should see `potsherd`, `datasets` and
`requirements.txt`.

## Step 4: Install what the app needs

```
pip install -r requirements.txt
```

"Requirement already satisfied" is fine. Doing this after every update is
safe and picks up any new package the app needs.

## Step 5: Run the app

Type each command on a single line.

| What it does | Command | Pictures go to |
| --- | --- | --- |
| Quick demo: a pot broken into 8 pieces, rebuilt | `python -m potsherd demo` | `output\demo` |
| Demo with both faces and 2 pieces lost | `python -m potsherd demo --two-sided --pieces 12 --missing 2` | `output\demo` |
| Ready-made 30-piece pot (about 40 s) | `python -m potsherd solve datasets/pot_30_pieces/fragments --original datasets/pot_30_pieces/original.png --truth datasets/pot_30_pieces/ground_truth.json --out output/pot_30` | `output\pot_30` |
| Plain pot, both faces, 2 lost (about 30 s) | `python -m potsherd solve datasets/pot_two_sided --out output/two_sided` | `output\two_sided` |
| Same pot, outside photos only | `python -m potsherd solve datasets/pot_two_sided --one-side --out output/one_side` | `output\one_side` |
| Your own sherd photos | `python -m potsherd solve path\to\your\photos --out output/mine` | `output\mine` |

Expected: the 30-piece pot gets all 30 right; the two-sided pot gets all
19 right with both faces, and only 14 of 19 with `--one-side`. For your own
photos, see [how to photograph sherds](photographing-sherds.md).

## Step 6: Look at the results

```
start output\pot_30\comparison.png
```

Replace `pot_30` with the folder from the table. Each folder holds
`comparison.png` (start here), `fragments.png`, `reassembled.png` and
`report.json` (set-aside pieces are listed under `fits_nowhere`).
`start output` opens the folder in File Explorer.

## Troubleshooting

| You see this | What it means | Fix |
| --- | --- | --- |
| `'pip' is not recognized` or `'python' is not recognized` | You are in PowerShell or Command Prompt | Open **Anaconda Prompt** from Start |
| `No module named potsherd` | You are in the outer folder, one level too high | Run the `cd` from Step 3, with the folder name twice |
| `No module named cv2` (or numpy, scipy) | Packages not installed | `pip install -r requirements.txt` |
| `The system cannot find the path specified` | Folder missing or ZIP not extracted | Extract the ZIP (Step 2) and compare folder names |
| `Could not open requirements file` | Wrong folder | Run the `cd` from Step 3 |
| New feature missing, results like before | Old copy, or pull request not merged | Check it says **Merged**, then redo Step 2 |
| `start` cannot find the file | The run didn't finish or folder name differs | Look for errors above; `start output` shows the folders |

Still stuck? Copy the last lines Anaconda Prompt shows and paste them to Claude.
