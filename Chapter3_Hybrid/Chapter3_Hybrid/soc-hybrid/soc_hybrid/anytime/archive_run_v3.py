"""Seal result files and verify the dated ZIP, without duplicating database caches."""
import argparse,json,os,zipfile
from pathlib import Path
from exact import digest
def archive(folder):
    dest=folder.with_name(folder.name+'.zip')
    if dest.exists():raise FileExistsError(dest)
    manifest=folder/'SHA256.json'
    records={p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob('*')) if p.is_file() and p!=manifest}
    manifest.write_text(json.dumps(records,sort_keys=True,indent=2)+'\n')
    tmp=dest.with_suffix('.zip.partial')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(folder.parent))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():raise ValueError('archive failed CRC verification')
    os.replace(tmp,dest)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);archive(p.parse_args().run)
