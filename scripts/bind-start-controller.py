#!/usr/bin/env python3
"""Pre-arm the owned start controller before launching through rig.sh."""
import argparse, os, subprocess, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--after',required=True)
p.add_argument('--mode',choices=('tree','classes','toggles'),required=True)
a=p.parse_args()
for attempt in range(240):
    found=[]
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():continue
        try:
            if d.stat().st_uid!=os.getuid():continue
            args=(d/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
            if args.count('--control')!=1:continue
            ctl=Path(args[args.index('--control')+1])
            if ctl.parent.parent==a.root and ctl.parent.name.startswith('run-gta6-') and ctl.parent.name>a.after:found.append((d.name,ctl))
        except (OSError,UnicodeError,IndexError):pass
    if found:
        assert len(found)==1,found
        pid,ctl=found[0]
        home=a.root.parent/'home-gta6'
        runs=list((home/'linux-runs').glob('*-'+pid))
        if runs:
            tools=Path(__file__).parent
            cmd=['python3',str(tools/'owned-start-controller.py'),'--mode',a.mode,'--toggle-list',str(tools/'light-toggles.json'),'--pid',pid,'--control',str(ctl),'--run-dir',str(runs[0]),'--template',str(tools/'elapsed-0140s.png')]
            print(pid,ctl,runs[0],flush=True)
            raise SystemExit(subprocess.call(cmd))
    time.sleep(.25)
raise SystemExit('No newly owned start appeared within60seconds')
