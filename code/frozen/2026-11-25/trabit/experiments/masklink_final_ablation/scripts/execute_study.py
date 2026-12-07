"""Run the complete queue with named checkpoints and retained failure logs."""
import subprocess
from time import strftime
from study_inputs import *

PYTHON = [sys.executable,'-B','-u']
SCRIPTS = STUDY/'scripts'


def stage(name,argv):
    path=STUDY/'logs'/f'{name}.log'
    print('start',name,strftime('%Y-%m-%d %H:%M:%S'),flush=True)
    with path.open('a',encoding='utf-8') as log:
        log.write(f'\nRun started {strftime("%Y-%m-%d %H:%M:%S")}\n')
        log.flush()
        process=subprocess.run([*PYTHON,str(SCRIPTS/argv[0]),*argv[1:]],stdout=log,stderr=subprocess.STDOUT)
    print('exit',name,process.returncode,flush=True)
    return process.returncode==0


def run():
    manifest=freeze_cases()
    state=STUDY/'logs/queue.json'
    result={}
    def enter(name,argv,requires=()):
        if any(result.get(x)!='complete' for x in requires):
            result[name]='dependency_failed'
        else:
            result[name]='running'
            write(state,result)
            result[name]='complete' if stage(name,argv) else 'failed'
        write(state,result)

    enter('check-frozen',['study_inputs.py','--audit'])
    basic=['run_study.py','trab-basics']
    enter('trabit-smoke',[*basic,'--scope','pilot'],['check-frozen'])
    enter('core-AB',basic,['trabit-smoke'])
    enter('trabit-calibrator-only',['run_study.py','trab-calibrator-only'],['check-frozen'])
    enter('ixi-smoke',['run_study.py','ixi-basic','--scope','pilot','--tags','C00','C11','C-final','C-final-static'],['check-frozen'])
    enter('core-C-paired',['run_study.py','ixi-basic','--tags','C00','C10','C01','C11','C-pool','C-final','C-final-noadapt','C-final-static'],['ixi-smoke'])
    enter('ixiglobal-train',['train_controls.py','global'],['ixi-smoke'])
    enter('core-C-global',['run_study.py','ixi-basic','--tags','C20'],['ixiglobal-train'])
    enter('ixi-static-match',['run_study.py','ixi-static-match'],['ixi-smoke'])
    enter('brats-smoke',['run_study.py','brats','--scope','pilot','--tags','D2','D3'],['check-frozen'])
    enter('core-D',['run_study.py','brats'],['brats-smoke'])
    enter('wide-train',['train_controls.py','wide'],['trabit-smoke'])
    enter('core-E',['run_study.py','capacity'],['wide-train'])
    enter('mechanism-F',['run_study.py','schedule'],['trabit-smoke'])
    enter('mechanism-G',['run_study.py','probability'],['ixi-smoke'])
    enter('packet-anchors',['frozen_anchors.py'])
    enter('edge-verification',['edge_verification.py'])
    enter('analysis',['summarize_study.py'])
    enter('deployment',['deployment.py'])
    enter('device-benchmark',['device_benchmark.py'])
    enter('figures',['figures.py'],['analysis','deployment'])
    if any(s!='complete' for s in result.values()):
        raise SystemExit(1)


if __name__=='__main__':
    run()
