def bench(label,arm,prefix='512',widths='1,4,5,6,7,8,9,12,16,24,32'):
    run(label,'bench',[],arm,False,[v/'bench',model,'--prefills',prefix,'--widths',widths,'--fa','on','--repeats','6','--warmup','2','--ctx','4096'])

if sys.argv[2]=='resume':
    bench('time-8',8)
    for arm in [108,116,4]:
        run('probe-'+str(arm),'sweep',['code','len2045'],arm)
        assert all(l.split()[-2]=='1' for l in (out/f'probe-{arm}/data').read_text().splitlines()[1:])
        bench('time-'+str(arm),arm)
    bench('time-0',0)
if sys.argv[2]=='screen':
    run('off','wide',['code','len2045'],0)
    for arm in [8,108,116,4]:
        run('probe-'+str(arm),'sweep',['code','len2045'],arm)
        if any(l.split()[-2]!='1' for l in (out/f'probe-{arm}/data').read_text().splitlines()[1:]):
            print('DRIFT',arm)
            break
        bench('time-'+str(arm),arm)
    bench('time-0',0)
if sys.argv[2]=='final':
    for i,arm in enumerate([0,1,1,0]):
        bench(f'time-{i}-{arm}',arm,'512,2045,2571')
    run('off','wide',['code','len2045'],0)
    run('serial','serial',['code','len2045'],1)
    for key in cases:
        run('wide-'+key,'wide',[key],1)
        run('all-'+key,'sweep',[key],1)
        run('narrow-'+key,'narrow',[key],1)
if sys.argv[2]=='tune':
    for arm in [208,408,404,804,406]:
        run('probe-'+str(arm),'sweep',['code'],arm)
        assert all(l.split()[-2]=='1' for l in (out/f'probe-{arm}/data').read_text().splitlines()[1:])
        bench('time-'+str(arm),arm)
if sys.argv[2]=='guarded':
    run('all-len2571','sweep',['len2571'],1)
    log=(out/'all-len2571/log').read_text()
    assert 'mmvq=15429(w>1:15429)' in log and 'cols=11 groups=1 calls=411 scalar=411' in log
    for i,arm in enumerate([0,1,1,0]):
        bench(f'time-{i}-{arm}',arm,'512,2045,2571')
    run('off','wide',['code','len2045'],0)
    run('serial','serial',['code','len2045'],1)
    for key in reversed(cases):
        run('wide-'+key,'wide',[key],1)
        if key!='len2571': run('all-'+key,'sweep',[key],1)
        run('narrow-'+key,'narrow',[key],1)
