"""Download the two cleaned behavioural files of Habermann & Buechel (2025) into data/.

Source: public GIN repository mahabermann/copain_data (folder behavioral_data/).
The original article lists its data under https://doi.org/10.12751/g-node.fpwjn2.
The files are not redistributed here; check the licence of the source repository before reuse.
"""
import os, urllib.request

BASE = "https://gin.g-node.org/mahabermann/copain_data/raw/master/behavioral_data/"
os.makedirs("data", exist_ok=True)
for study in (1, 2):
    name = f"copain_data_clean_study_{study}.txt"
    dest = os.path.join("data", name)
    if os.path.exists(dest):
        print("already present:", dest)
        continue
    print("downloading", name)
    urllib.request.urlretrieve(BASE + name, dest)
print("done")
