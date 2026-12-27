"""Bedientest der Oberflaeche (braucht einen Bildschirm, z. B. xvfb-run)."""
import os,sys,time,shutil,signal,tempfile
def main():
    T=tempfile.mkdtemp();os.environ.update(XDG_CONFIG_HOME=T+'/c',XDG_CACHE_HOME=T+'/k');shot=os.environ.get('SHOTS')
    import numpy as np,json
    from PIL import Image
    os.makedirs(T+'/c/upscalinator');json.dump(dict(lang='de',start=dict(up_model='schnell',up_mode='x2')),open(T+'/c/upscalinator/config.json','w'))
    im=Image.open(sys.argv[1]).convert('RGB');im.resize((520,760)).save(T+'/eins.png');im.crop((100,50,500,400)).save(T+'/zwei äöü #1.jpg',quality=92);open(T+'/kaputt.jpg','wb').write(b'nix')
    from upscalinator import gui
    from PySide6.QtCore import Qt,QPoint,QPointF
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox
    boxes=[];QMessageBox.warning=staticmethod(lambda *a:boxes.append(a[2]));QMessageBox.question=staticmethod(lambda *a:QMessageBox.Yes)
    errs=[];sys.excepthook=lambda *e:(errs.append(e),sys.__excepthook__(*e))
    app,w=gui.run(['x',T+'/eins.png',T+'/zwei äöü #1.jpg'])
    def wait(c,t=120,n=''):
        t0=time.time()
        while time.time()-t0<t:
            app.processEvents();time.sleep(.005)
            if errs:raise SystemExit('Ausnahme')
            if c():return
        raise SystemExit('ZEIT ABGELAUFEN '+n)
    def snap(n):
        for _ in range(12):app.processEvents();time.sleep(.01)
        if shot:w.grab().save(f'{shot}/{n}.png')
    def ok(n):print('ok  ',n,flush=True)
    snap('0_leer') if 0 else None
    wait(lambda:w.img is not None and w.cur.note,n='laden');assert w.cur.s['face_on'],w.cur.note;ok('Laden + Autopilot')
    w.w['up_model'].setCurrentIndex(w.w['up_model'].findData('schnell'));assert w.cur.s['up_model']=='schnell'
    wait(lambda:w.canvas.patch is not None and w.canvas.busy_rect is None,n='vorschau');snap('1_vorschau');ok('KI-Vorschau')
    # Jeder Schalter per Mausklick; doppelter Durchgang mit jedem Modell
    for card in w.cards.values():card.open(True)
    sw=[(k,x) for k,x in w.w.items() if isinstance(x,gui.QCheckBox)]+[(k+'_on',w.cards[k].sw) for k in('nr','sh','face','hdr')]
    for m in('foto','detail','kunst','schnell','none'):
        w.w['up_model'].setCurrentIndex(w.w['up_model'].findData(m))
        for k,x in sw:
            v=w.cur.s[k];use=not(m=='none' and k=='up_two_pass');assert x.isEnabled()==use,(m,k)
            for _ in range(2):
                QTest.mouseClick(x,Qt.LeftButton,pos=QPoint(12,x.height()//2));app.processEvents()
                if use:assert w.cur.s[k]!=v and x.isChecked()==w.cur.s[k],(m,k);v=w.cur.s[k]
                else:assert w.cur.s[k]==v
    ok('Alle Schalter per Mausklick mit allen Modellen');snap('10_gesperrt')
    w.w['up_model'].setCurrentIndex(w.w['up_model'].findData('schnell'));w.cards['face'].sw.setChecked(False);w.last_sig=None;w.canvas.patch=None;w.schedule(True)
    wait(lambda:w.canvas.patch is not None and w.canvas.busy_rect is None and not w.waiting('preview'),n='einfach');a1=w.canvas.patch
    w.speed.clear();w.speed.update(schnell2=a1[0][2]*a1[0][3]/3);w.w['up_two_pass'].click();snap('11_doppelt');wait(lambda:w.canvas.patch is not None and w.canvas.patch is not a1 and w.canvas.busy_rect is None and not w.waiting('preview'),n='doppelt');a2=w.canvas.patch
    x0,y0=max(a1[0][0],a2[0][0]),max(a1[0][1],a2[0][1]);cut=lambda a:a[1][(y0-a[0][1])*2:(y0-a[0][1])*2+120,(x0-a[0][0])*2:(x0-a[0][0])*2+120].astype(float)/257;d=np.abs(cut(a1)-cut(a2)).mean();assert d>.3,d;ok('Doppelter Durchgang aendert die Vorschau (%.1f)'%d);w.w['up_two_pass'].click();w.cards['face'].sw.setChecked(True)
    wait(lambda:w.canvas.patch is not a2 and w.canvas.busy_rect is None and not w.waiting('preview') and not w.preview_timer.isActive(),n='zurueck')
    p0=w.canvas.patch;w.w['exposure'].sl.setValue(500);wait(lambda:not w.canvas.timer.isActive(),5);assert w.cur.s['exposure']==.5 and w.canvas.patch is p0;ok('Farbregler ohne neue KI-Rechnung');w.reset_color();assert w.cur.s['exposure']==0
    w.auto_color();ok('Auto-Farbe')
    # Zoom
    w.canvas.set_zoom(3,QPointF(400,300));assert w.canvas.zoom==3;snap('2_zoom');w.canvas.fit_view()
    # Radierpinsel
    w.b_erase.click();assert w.canvas.tool=='erase' and w.tb.isVisible();c=w.canvas;a=c.to_view(300,120).toPoint()
    QTest.mousePress(c,Qt.LeftButton,pos=a);QTest.mouseMove(c,a+QPoint(20,5));QTest.mouseRelease(c,Qt.LeftButton,pos=a+QPoint(20,5));assert c.mask.any() and w.b_do.isEnabled();snap('3_pinsel')
    before=np.array(w.img);w.b_do.click();wait(lambda:w.cur.patches,n='entfernen');assert not np.array_equal(before,w.img);ok('Objekt entfernen');w.undo();assert np.array_equal(before,w.img) and not w.cur.patches;ok('Rueckgaengig')
    w.dust();wait(lambda:not w.waiting('dust'));ok('Staubsuche');
    if c.mask is not None and c.mask.any():w.do_erase();wait(lambda:not w.waiting("erase"),300,"staub entfernen")
    # Zuschneiden
    w.set_tool('crop');q=c.rect_view(c.crop_rect());QTest.mousePress(c,Qt.LeftButton,pos=q.topLeft().toPoint());QTest.mouseMove(c,q.topLeft().toPoint()+QPoint(60,80));QTest.mouseRelease(c,Qt.LeftButton,pos=q.topLeft().toPoint()+QPoint(60,80))
    assert w.cur.s['crop'] and w.cur.s['crop'][0]>.05;c.set_ratio(1.0);r=c.crop_rect();assert abs(r.width()-r.height())<2;snap('4_zuschnitt');w.set_tool(None);ok('Zuschneiden')
    # Drehen/Spiegeln: Bildinhalt, Retusche und Zuschnitt passen zusammen
    w.cur.patches=[(30,40,np.full((50,20,3),65535,np.uint16))];w.rebuild();v0=np.array(w.img);cr=w.cur.s['crop']
    w.rotate(1);wait(lambda:w.img is not None and w.img.shape[0]==v0.shape[1] and not w.waiting('load'));assert np.array_equal(w.img,np.rot90(v0,-1))
    w.mirror();wait(lambda:not w.waiting('load') and np.array_equal(w.img,np.rot90(v0,-1)[:,::-1]),n='spiegeln');w.rotate(-1);wait(lambda:not w.waiting('load') and np.array_equal(w.img,np.rot90(np.rot90(v0,-1)[:,::-1],1)),n='drehen')
    w.mirror();wait(lambda:not w.waiting('load'));w.rotate(1);wait(lambda:not w.waiting('load'));w.rotate(1);wait(lambda:not w.waiting('load') and np.array_equal(w.img,v0),n='rundreise');ok('Drehen und Spiegeln');w.cur.patches=[];w.rebuild()
    # Gesichter
    wait(lambda:w.cur.faces and not w.waiting('analyse'),n='gesichter');w.b_faces.setChecked(True);w.toggle_face(0);assert w.cur.s['face_skip']==[0];snap('5_gesichter');w.toggle_face(0);w.b_faces.setChecked(False);ok('Gesichterauswahl')
    w.set_tool('subject');snap('6_motiv');w.set_tool('crop');snap('6b_wechsel');V=[x for x in w.tb.children() if hasattr(x,'isVisible') and x.isVisible()];assert not [1 for a in V for b in V if a is not b and a.geometry().intersects(b.geometry())],V;w.set_tool(None);assert len(w.cur.faces)==3 and w.cur.note['faces']==3,len(w.cur.faces)
    w.cur.s['crop']=None;w.sync()
    # Export
    w.ex['folder']=T+'/aus';os.makedirs(T+'/aus');w.b_go.click();assert w.export_id;wait(lambda:w.export_id is None,300,'export');f=os.listdir(T+'/aus');assert len(f)==1 and Image.open(T+'/aus/'+f[0]).size[0]>=520,f;ok('Export '+f[0]);snap('7_fertig')
    # Stapel mit defekter Datei
    w.add([T+'/kaputt.jpg']);wait(lambda:not w.waiting('load'));w.film.setCurrentRow(0);wait(lambda:w.img is not None);w.export(True);wait(lambda:w.export_id is None,400,'stapel');assert len(os.listdir(T+'/aus'))==3 and len(boxes)==1 and 'kaputt' in boxes[0],(os.listdir(T+'/aus'),boxes);ok('Stapel mit defekter Datei');assert not [x for x in os.listdir(T+'/aus') if 'part' in x]
    # Abbrechen
    w.cur.s.update(up_model='foto',up_mode='x4');w.export(False);wait(lambda:w.bar.value()>0,60);w.stop();wait(lambda:w.export_id is None,60,'abbruch');assert len(os.listdir(T+'/aus'))==3;ok('Abbrechen')
    w.cur.s.update(up_model='schnell',up_mode='x2');w.sync()
    # KI-Prozess stuerzt waehrend des Exports ab -> Neustart und Wiederholung
    w.export(False);wait(lambda:w.bar.value()>0,60);os.kill(w.link.p.pid,signal.SIGSEGV);wait(lambda:w.export_id is None,300,'absturz');assert len(os.listdir(T+'/aus'))==4,os.listdir(T+'/aus');ok('Absturz des KI-Prozesses abgefangen, Export trotzdem fertig')
    w.cur.touched=False;w.schedule(True);wait(lambda:w.canvas.patch is not None,200,'vorschau 2')
    for r in(1,0,2,0,1):w.film.setCurrentRow(r);[app.processEvents() for _ in range(3)]
    wait(lambda:w.cur is w.items[1] and w.img is not None and w.cur.note,n='schnellwechsel');assert w.img.shape[1]==400;ok('Schneller Bildwechsel')
    w.licences();snap('9_lizenzen');[w.lic.findChildren(gui.QListWidget)[0].setCurrentRow(i) for i in range(w.lic.findChildren(gui.QListWidget)[0].count())];assert w.lic.findChildren(gui.QPlainTextEdit)[0].toPlainText();w.lic.close();ok('Lizenzfenster')
    w.apply_all();w.fill_presets();[a.trigger() for a in w.pmenu.actions()[2:4]];w.reset();w.film.item(0).setSelected(True);n=len(w.items);w.remove();assert len(w.items)<n;ok('Presets, Uebertragen, Entfernen')
    while w.items:w.film.setCurrentRow(0);w.film.item(0).setSelected(True);w.remove()
    app.processEvents();assert w.cur is None;snap('8_leer');w.close();assert not errs;assert not [x for x in os.listdir(T+'/k/upscalinator') if x!='absturz.log'],os.listdir(T+'/k/upscalinator');ok('Beenden, keine Reste im Zwischenspeicher');shutil.rmtree(T)
if __name__=='__main__':
    r=0
    try:main()
    except SystemExit as e:print('FEHLER',e);r=1
    except BaseException:
        import traceback;traceback.print_exc();r=1
    import multiprocessing as mp;[p.kill() for p in mp.active_children()];sys.stdout.flush();os._exit(r)
