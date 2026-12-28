#!/usr/bin/env python3
"""Guard an explicitly owned start; leave CONTINUE promptly and record one tree check."""
import argparse, hashlib, json, os, time
from pathlib import Path
from PIL import Image
p=argparse.ArgumentParser()
p.add_argument('--mode', choices=('tree','classes','toggles'), default='tree')
p.add_argument('--toggle-list', type=Path)
p.add_argument('--pid', type=int, required=True)
p.add_argument('--control', type=Path, required=True)
p.add_argument('--run-dir', type=Path, required=True)
p.add_argument('--template', type=Path, required=True)
p.add_argument('--elf-sha256', default='ef2e1c7d7f05d5d54301c40555160aa684167db0513c15cb87e40f198f6a7c04')
a=p.parse_args()
proc=Path('/proc')/str(a.pid)
assert proc.stat().st_uid==os.getuid()
argv=(proc/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
assert argv.count('--control')==1 and Path(argv[argv.index('--control')+1])==a.control
assert not a.control.is_symlink() and a.run_dir.name.endswith('-'+str(a.pid))
assert hashlib.sha256((proc/'exe').read_bytes()).hexdigest()==a.elf_sha256
identity=(proc/'stat').read_text().rsplit(')',1)[1].split()[19]
def age():
    assert (proc/'stat').read_text().rsplit(')',1)[1].split()[19]==identity
    return float(Path('/proc/uptime').read_text().split()[0])-int(identity)/os.sysconf('SC_CLK_TCK')
def send(s):
    age()
    fd=os.open(a.control,os.O_WRONLY|os.O_APPEND|os.O_NOFOLLOW)
    try: os.write(fd,(s+'\n').encode())
    finally: os.close(fd)
def grid(f):
    with Image.open(f) as im: return list(im.convert('RGB').resize((16,9),Image.Resampling.BOX).getdata())
def digest(f):
    with Image.open(f) as im: return hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
template=digest(a.template)
toggles=json.loads(a.toggle_list.read_text()) if a.mode=='toggles' else []
assert a.mode!='toggles' or 1<=len(toggles)<=10
schedule=[]; active=None
for round_no in (1,2):
    for i,item in enumerate(toggles):
        base=8+(round_no-1)*60+i*6
        tag=f"toggle-r{round_no}-{i+1:02d}-{item['name']}"
        schedule.extend([(base,'off',item,tag),(base+2,'off-shot',item,tag),(base+3,'on',item,tag),(base+5,'on-shot',item,tag)])
schedule.sort(key=lambda e:e[0]); action_index=0
seen=set(); first_menu=None; pressed=False; retried=False; post=[]; white=None; last=-1
with (a.run_dir/'start-controller.jsonl').open('x') as out:
    def record(**kw): out.write(json.dumps(dict(second=round(age(),2),**kw))+'\n'); out.flush()
    try:
        while age()<420:
            second=int(age())
            if second>=5 and second!=last:
                send(f'shot elapsed-{second:04d}s'); last=second
            if second>=10 and not pressed:
                send('press cross 0.2s'); pressed=True; record(action='fixed X')
            for f in sorted(a.run_dir.glob('elapsed-????s.png')):
                if f.name in seen: continue
                try: h=digest(f); g=grid(f)
                except (OSError,ValueError): continue
                seen.add(f.name); sec=int(f.stem.split('-')[1][:-1])
                menu=h==template
                if menu and first_menu is None: first_menu=sec
                if pressed and sec>=15+5*len(post) and len(post)<2:
                    post.append(h); record(file=f.name,menu=menu,after_press=len(post))
                    if len(post)==1 and menu:
                        send('press cross 0.2s'); retried=True; record(action='retry X after unchanged next picture')
                    if len(post)==2 and post[0]==post[1]:
                        record(action='quit',reason='two unchanged pictures after X'); send('quit'); raise SystemExit
                if menu and first_menu is not None and sec-first_menu>=20:
                    record(action='quit',reason='CONTINUE remained for 20 seconds'); send('quit'); raise SystemExit
                if sec>=60 and white is None and sum(min(rgb)>=235 for rgb in g[16:-16])/112>=.98:
                    send('treecheck 1072f86400:4:30\nnote treecheck-armed-at-white' if a.mode=='tree' else 'note diagnostic-white-start')
                    white=sec; record(action='treecheck armed' if a.mode=='tree' else 'diagnostic white onset',file=f.name)
            if white is not None:
                log=(a.run_dir/'prism5.log').read_text(errors='replace')
                if a.mode=='toggles':
                    while action_index<len(schedule) and age()-white>=schedule[action_index][0]:
                        _,action,item,tag=schedule[action_index]
                        if action=='off':
                            assert active is None
                            send('note '+tag+'-off\nskipcs '+item['cs']); active=item['cs']
                        elif action=='on':
                            assert active==item['cs']
                            send('note '+tag+'-on\nskipcs '+item['cs']); active=None
                        else: send('shot '+tag+('-off' if action=='off-shot' else '-on'))
                        record(action=action,program=item['cs'],name=item['name'],round=tag.split('-')[1]); action_index+=1
                    if action_index==len(schedule) and age()-white>=130:
                        assert active is None
                        record(action='quit',reason='both toggle rounds complete and all programs restored'); send('profile report\nquit'); break
                if a.mode=='classes' and age()-white>=60 and 'tap cs 0x10718e5400 res 1' in log and 'tap cs 0x10718e5400 res 2' in log:
                    record(action='quit',reason='60 seconds after white; raw classes and arguments saved'); send('profile report\nquit'); break
                if a.mode=='tree' and 'treecheck: ' in log and 'object trees:' in log and log.count('tap args cs 0x1072f86400 ')+log.count('tap args cpu cs 0x1072f86400 ')>=40:
                    record(action='quit',reason='tree report and at least 40 argument samples saved'); send('profile report\nquit'); break
                if a.mode!='toggles' and age()-white>90:
                    record(action='quit',reason='diagnostic timeout after white'); send('profile report\nquit'); break
            time.sleep(.1)
        else: record(action='quit',reason='420 second deadline'); send('quit')
    except FileNotFoundError: record_error='process ended'
