//! Isolated CPU race with synthetic descriptors and fake remembered views. No game/GPU work.
use super::*;
use super::super::{exec,tune};
use ash::vk::Handle;
use rdna::translate::{ImageDim,NumClass};
const KIND:Kind=(ImageDim::D2,NumClass::Float,false);
fn texture(n:u32)->Tsharp {Tsharp::decode(&[0x7_9800_00+n*64,56<<20,0,9<<28|0xFAC,0,0,0,0])}
fn get(memo:bool,entries:&[Option<Tsharp>],count:usize,ims:&mut Vec<hal::Image>,spare:&mut Vec<Vec<hal::ImageBinding>>)->Vec<hal::ImageBinding> {
    ims.clear();let none=hal::ImageView::from_raw(1);
    if !memo {return exec::table_infos((KIND.0,KIND.1),none,count as u32,entries,5,ims,&mut exec::SeenViews::new(),spare).unwrap();}
    let mut infos=spare.pop().unwrap_or_default();
    // These D2, type9 descriptors have no dimension override, as in table_view_dim.
    assert!(bindings(KIND,none,count,entries,5,|t| images::table_entry_bound(t,KIND.0).then_some(None),|t,w| images::held_view(t,w,5),ims,&mut infos));infos
}
fn image_set(ims:&[hal::Image])->Vec<u64> {let mut v:Vec<_>=ims.iter().map(|i|i.as_raw()).collect();v.sort_unstable();v.dedup();v}
#[test]
#[ignore="isolated CPU race; run alone"]
fn small_table_memo_race() {
    assert!(tune::set("table_memo",0));
    for n in [16usize,32,63,64] {for count in [n,1023] {for working in [4usize,40] {
        let tables:Vec<Vec<_>>=(0..working).map(|k|(0..n).map(|i|(i%9!=3).then(||texture((k*128+i% (n/2))as u32))).collect()).collect();
        let seed=|| tables.iter().flatten().flatten().for_each(|t|images::HeldView::sample(t.base,t.base>>8,5).remember(t,None));
        seed();TABLES.with_borrow_mut(|m|m.clear());
        // Check EVERY binding word in order and the complete set of referenced images,
        // on creation and reuse. Different vector duplication/order is harmless.
        for _ in 0..2 {for table in &tables {
            let (mut ai,mut bi)=(Vec::new(),Vec::new());
            let a=get(false,table,count,&mut ai,&mut Vec::new());let b=get(true,table,count,&mut bi,&mut Vec::new());
            assert_eq!(a.iter().map(hal::binding_key).collect::<Vec<_>>(),b.iter().map(hal::binding_key).collect::<Vec<_>>());
            assert_eq!(image_set(&ai),image_set(&bi));
        }}
        let round=|memo:bool| {
            TABLES.with_borrow_mut(|m|m.clear());seed();
            let(mut ims,mut spare)=(Vec::new(),Vec::new());
            // Identical warm-up stream for both algorithms. 40 tables overflow the real32.
            for table in &tables {let infos=get(memo,table,count,&mut ims,&mut spare);spare.push(infos);}
            let at=std::time::Instant::now();
            for d in 0..800 {let infos=get(memo,std::hint::black_box(&tables[d%working]),count,&mut ims,&mut spare);std::hint::black_box(&infos);spare.clear();spare.push(infos);}
            at.elapsed().as_nanos()as f64/800.0
        };
        let mut took=[Vec::new(),Vec::new()];let mut wins=0;
        for pair in 0..6 {let mut p=[0.;2];for k in if pair%2==0 {[0,1]}else{[1,0]} {p[k]=round(k==1);}wins+=(p[1]<p[0])as usize;
            eprintln!("SMALL_PAIR entries={n} slots={count} tables={working} pair={pair} each_ns={:.2} memo_ns={:.2}",p[0],p[1]);
            for k in 0..2 {took[k].push(p[k]);}
        }
        took.iter_mut().for_each(|v|v.sort_by(f64::total_cmp));
        let median=|v:&Vec<f64>|(v[2]+v[3])/2.;
        eprintln!("SMALL_RESULT entries={n} slots={count} tables={working} each_ns={:.2} memo_ns={:.2} wins={wins}/6 ALL_BINDING_KEYS_AND_IMAGE_SETS_EQUAL",median(&took[0]),median(&took[1]));
    }}}
    assert!(tune::set("table_memo",0));
}
