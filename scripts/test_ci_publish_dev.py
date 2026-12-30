#!/usr/bin/env python3
"""Offline publisher regressions. All gh calls use a local fake; nothing is published."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAKE_GH = r'''#!/usr/bin/env python3
import json,os,shutil,sys
from pathlib import Path
root=Path(os.environ['FAKE_RELEASE']); a=sys.argv[1:]
with (root/'calls').open('a') as f:f.write(json.dumps(a)+'\n')
if a[:2]==['release','view']:
 if '--json' in a:
  print(json.dumps({'assets':[{'name':p.name} for p in (root/'assets').iterdir()]}))
elif a[:2]==['release','download']:
 if os.environ.get('FAIL_DOWNLOAD'):sys.exit(1)
 shutil.copyfile(root/'assets/dev.json',a[a.index('-O')+1])
elif a[:2]==['release','upload']:
 src=Path(a[3]);shutil.copyfile(src,root/'assets'/src.name)
elif a[:2]==['release','delete-asset']:
 (root/'assets'/a[3]).unlink()
elif a[:2]==['release','edit']:
 (root/'release-text').write_text(Path(a[a.index('--notes-file')+1]).read_text())
elif a[:2]==['api','-X']:
 (root/'tag').write_text(a[a.index('-f')+1])
else:sys.exit('unexpected gh call: '+str(a))
'''


class Publisher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='ci-publish-')
        self.root = Path(self.tmp.name)
        self.release = self.root/'remote'
        (self.release/'assets').mkdir(parents=True)
        (self.root/'bin').mkdir()
        fake = self.root/'bin/gh'
        fake.write_text(FAKE_GH)
        fake.chmod(0o755)
        self.sha = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        self.count = 0

    def tearDown(self):
        self.tmp.cleanup()

    def publish(self, build, platforms, *, fail_download=False):
        self.count += 1
        work = self.root/f'job-{self.count}'
        (work/'scripts').mkdir(parents=True)
        (work/'packages').mkdir()
        for name in ['ci-publish-dev.sh','ci-manifest.py']:
            shutil.copyfile(ROOT/'scripts'/name,work/'scripts'/name)
        version=f'0.1.99-dev.{build}'
        suffix={'windows':'windows-x86_64.zip','linux':'linux-x86_64.tar.gz','macos':'macos.dmg'}
        for platform in platforms:
            (work/'packages'/f'PriSm5-{version}-{suffix[platform]}').write_bytes(f'{platform}:{build}'.encode())
        env=dict(os.environ,PATH=str(self.root/'bin')+os.pathsep+os.environ['PATH'],
                 FAKE_RELEASE=str(self.release),GITHUB_REPOSITORY='offline/fixture',
                 GITHUB_STEP_SUMMARY=str(work/'summary'),
                 SHA=self.sha,VERSION=version,BUILD=str(build))
        # Worktrees use a .git file. Let git resolve it once, without copying repository data.
        env['GIT_DIR']=subprocess.check_output(['git','rev-parse','--absolute-git-dir'],cwd=ROOT,text=True).strip()
        if fail_download:env['FAIL_DOWNLOAD']='1'
        result=subprocess.run(['bash','scripts/ci-publish-dev.sh'],cwd=work,env=env,text=True,capture_output=True)
        return result

    def manifest(self):
        m=json.loads((self.release/'assets/dev.json').read_text())
        for p in m['packages'].values():
            data=(self.release/'assets'/p['name']).read_bytes()
            self.assertEqual(len(data),p['size'])
            self.assertEqual(hashlib.sha256(data).hexdigest(),p['sha256'])
        return m

    def okay(self,build,platforms):
        result=self.publish(build,platforms)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        return self.manifest()

    def test_late_mac_keeps_newer_windows_linux_and_release_text(self):
        self.okay(10,['windows','linux','macos'])
        self.okay(12,['windows','linux'])
        old_text=(self.release/'release-text').read_bytes()
        m=self.okay(11,['macos'])
        self.assertEqual(m['build'],12)
        self.assertEqual({k:v['build'] for k,v in m['packages'].items()},
                         {'windows-x86_64':12,'linux-x86_64':12,'macos-arm64':11})
        self.assertEqual((self.release/'release-text').read_bytes(),old_text)
        self.assertEqual((self.release/'tag').read_text(),'sha='+self.sha)

    def test_mac_first_and_same_build_join(self):
        self.okay(10,['macos'])
        m=self.okay(10,['windows','linux'])
        self.assertEqual(len(m['packages']),3)
        self.assertTrue(all(p['build']==10 for p in m['packages'].values()))

    def test_older_or_equal_package_does_not_touch_published_assets(self):
        self.okay(12,['windows','linux','macos'])
        before={p.name:p.read_bytes() for p in (self.release/'assets').iterdir()}
        self.okay(11,['windows','linux','macos'])
        self.okay(12,['macos'])
        self.assertEqual({p.name:p.read_bytes() for p in (self.release/'assets').iterdir()},before)

    def test_manifest_upload_is_last_before_pruning(self):
        self.okay(10,['windows','linux'])
        calls=[json.loads(l) for l in (self.release/'calls').read_text().splitlines()]
        uploaded=[a[3] for a in calls if a[:2]==['release','upload']]
        self.assertEqual(uploaded[-1],'dev.json')
        self.assertEqual(len(uploaded),3)

    def test_existing_manifest_download_failure_does_not_publish(self):
        self.okay(12,['windows','linux','macos'])
        before={p.name:p.read_bytes() for p in (self.release/'assets').iterdir()}
        (self.release/'calls').write_text('')
        result=self.publish(11,['macos'],fail_download=True)
        self.assertNotEqual(result.returncode,0)
        self.assertEqual({p.name:p.read_bytes() for p in (self.release/'assets').iterdir()},before)
        calls=[json.loads(l) for l in (self.release/'calls').read_text().splitlines()]
        self.assertFalse(any(a[:2]==['release','upload'] for a in calls))


class Workflow(unittest.TestCase):
    def test_offline_mac_does_not_block_other_developer_packages(self):
        # Read the explicit job graph in this workflow (not a general YAML parser).
        source=(ROOT/'.github/workflows/release.yml').read_text()
        starts=list(re.finditer(r'^  ([\w-]+):\n',source,re.M))
        jobs={m[1]:source[m.end():starts[i+1].start() if i+1<len(starts) else len(source)]
              for i,m in enumerate(starts)}
        def needs(name):
            m=re.search(r'^    needs: (.+)$',jobs[name],re.M)
            return re.findall(r'[\w-]+',m[1]) if m else []
        def dependencies(name):
            direct=set(needs(name))
            return direct.union(*(dependencies(n) for n in direct))
        self.assertNotIn('macos',dependencies('publish-dev'))
        self.assertIn('macos',dependencies('publish-dev-macos'))
        self.assertNotIn('windows',dependencies('publish-dev-macos'))
        for name in ['publish-dev','publish-dev-macos']:
            self.assertIn('ci',dependencies(name))
            self.assertIn('runtime',dependencies(name))
            for field in ['group: publish-dev','cancel-in-progress: false','queue: max']:
                self.assertRegex(jobs[name],re.compile(r'^      '+re.escape(field)+r'$',re.M))
            for gate in ['ci','runtime']:
                self.assertIn(f"needs.{gate}.result == 'success'",jobs[name])
        self.assertEqual(set(needs('publish')),{'prepare','ci','runtime','windows','linux','macos'})
        for name,artifacts in [('publish-dev',{'windows','linux'}),('publish-dev-macos',{'macos'})]:
            downloads=re.findall(r'uses: actions/download-artifact@\S+\n        with:\n          name: (\S+)',jobs[name])
            self.assertEqual(set(downloads),artifacts)


if __name__=='__main__':
    unittest.main()
