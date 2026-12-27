"""Stuerzt ein KI-Netz auf der GPU ab, wechselt nur dieses auf die CPU (mit Software-Vulkan)."""
import os,sys,time,tempfile
def main():
    T=tempfile.mkdtemp();os.environ.update(XDG_CONFIG_HOME=T+'/c',XDG_CACHE_HOME=T+'/k',UPSCALINATOR_ALLOW_SOFTWARE_GPU='1',UPSCALINATOR_TEST_CRASH='gesicht')
    import json;os.makedirs(T+'/c/upscalinator');json.dump(dict(lang='de',auto_open=False,start=dict(up_model='none',up_mode='x1',face_on=True)),open(T+'/c/upscalinator/config.json','w'))
    from PIL import Image
    Image.open(sys.argv[1]).convert('RGB').resize((260,380)).save(T+'/g.png')
    from upscalinator import gui
    app,w=gui.run(['x',T+'/g.png']);txt=[];say=w.say;w.say=lambda t:(txt.append(t),say(t))
    def wait(c,n,t=250):
        t0=time.time()
        while not c():
            app.processEvents();time.sleep(.01)
            if time.time()-t0>t:print('ZEIT',n,txt);os._exit(1)
    wait(lambda:w.canvas.patch is not None and w.cur.faces,'vorschau');print('Geraet:',w.dev.text(),'| nur CPU:',w.link.cpu_only,'|',[t for t in txt if 'stabil' in t])
    assert w.link.cpu_only=={'gesicht'} and w.link.device=='auto' and 'CPU' not in w.dev.text()
    w.b_go.click();wait(lambda:w.export_id is None,'export');assert w.batch_ok==1 and w.link.cpu_only=={'gesicht'}
    print('Protokoll:',open(T+'/k/upscalinator/absturz.log').readline().strip());w.close();assert json.load(open(T+'/c/upscalinator/config.json'))['cpu_only']==['gesicht'];print('ok   Absturz abgefangen, GPU bleibt aktiv')
if __name__=='__main__':
    r=1
    try:main();r=0
    except BaseException:
        import traceback;traceback.print_exc()
    sys.stdout.flush();import multiprocessing as mp;[p.kill() for p in mp.active_children()];os._exit(r)
