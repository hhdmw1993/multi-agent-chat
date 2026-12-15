// Shared artwork for the room, portraits and opening illustration.
const RoundtableArt = (() => {
  const members = [
    {tint:'#e6d8ba', jacket:'#f9f3e3'},
    {tint:'#cddfd2', jacket:'#487461'},
    {tint:'#cfdbe5', jacket:'#58768a'},
    {tint:'#f0d3be', jacket:'#b86d47'}
  ];
  function studio(canvas,scale){
    const c=canvas.getContext('2d');
    c.scale(scale,scale);
    c.lineCap='round';c.lineJoin='round';
    function paint(p,fill,line,w=1){
      if(fill){c.fillStyle=fill;c.fill(p)}
      if(line){c.strokeStyle=line;c.lineWidth=w;c.stroke(p)}
    }
    const path=(d,fill,line,w)=>paint(new Path2D(d),fill,line,w);
    const mark=(d,line,w)=>path(d,null,line,w);
    function oval(x,y,rx,ry,fill,line,w,rot=0){
      const p=new Path2D();p.ellipse(x,y,rx,ry,rot,0,2*Math.PI);paint(p,fill,line,w)
    }
    return {c,path,mark,oval};
  }
  function drawPortrait(el,i,bare=false,alt=null){
    const {c,path,mark,oval}=studio(el,bare ? 1 : el.width/96);
    const tone=alt||members[i],ink='#252c2a',skin='#f8e5c9',shade='#dca88c',white='#fff9eb',hair=i===3?'#382e29':'#28312e';
    const outline=(d,f,w=1.65)=>path(d,f,ink,w),line=(d,w=1.5)=>mark(d,ink,w);
    if(!bare){c.fillStyle=tone.tint;c.fillRect(0,0,96,96)}
    if(i===2||i===3){c.translate(96,0);c.scale(-1,1)}
    if(i===0){
      outline('M24 67Q18 67 17 61C24 61 16 46 21 31Q24 13 42 12C52 8 68 15 72 28C77 42 66 53 78 60Q76 65 70 66L73 67Q51 80 24 67Z',hair);
      mark('M31 22 Q21 32 26 52 Q27 64 21 63 M34 20 Q26 32 28 44 M64 23 Q72 30 69 44','#627068',1)
    }
    if(i===1){
      outline('M36 22C29-1 6 10 15 26C13 30 18 33 25 34L31 31Z',hair);
      mark('M19 25Q17 16 25 14 M21 26Q20 20 27 18','#7e877c',1.25);
      outline('M41 15C25 14 15 28 18 43Q20 56 33 63L46 63L63 39L71 37Q71 17 55 14Z',hair);
      line('M19 52Q15 42 20 38 M13 18Q13 8 26 9',1.1)
    }
    if(i===2||i===3){
      outline('M41 14Q17 17 20 41Q20 54 32 64L45 60L66 33L69 27Z',hair)
    }
    outline('M6 103 Q9 82 25 77L39 69L59 69L76 79Q87 83 91 104Z',tone.jacket);
    outline('M36 53Q39 70 32 73L49 88L60 75Q55 72 57 59Z',skin);
    path('M38 59L56 64L56 70Q48 72 38 64Z',shade);
    if(i===0||i===2){
      outline('M32 70L49 81L58 70L68 75L61 88L51 83L48 102L44 102L47 83L37 89L27 75Z',white,1.4);
      line('M32 78L38 84M62 77L59 83M24 92L23 99M74 89L78 98',1.1);
      oval(50.5,92,1,1,ink)
    }else if(i===1){
      outline('M27 73L36 68Q45 80 57 70L62 76Q46 91 27 73Z',white,1.5);
      line('M18 86L21 94M30 82Q46 93 63 80M73 85L76 94',1.3);
      mark('M33 85Q48 94 63 83',white,.85)
    }else{
      outline('M33 69Q48 73 58 68L61 80Q45 87 31 78Z','#34312b');
      path('M32 79Q45 83 60 80L57 99L43 101Z','#34312b');
      line('M31 72L21 80L31 83L26 87L36 99M60 71L71 82L64 84L68 88L61 97',1.5)
    }
    // A continuous cheek and a single nose keep the three-quarter view readable at icon size.
    const jaw=i===3
      ? 'C70 57 67 63 63 66Q58 69 51 67Q40 63 35 56'
      : 'C69.4 60 64 66 56 67C48 68 39 63 35 56';
    outline('M33 45Q31 26 47 22C60 19 68 26 68.5 38C68.7 42 70 46 69.7 51'+jaw+'Q28 58 26 51C24 45 28 42 33 45Z',skin);
    path('M36 54C39 60 48 65 56 66.2C48 67 39 62 35 56Q29 57 27 51Q30 55 36 54Z',shade);
    mark('M29 48Q32 47 33 51','#9e6a50',1.1);

    const glasses=i===2;
    const cheek=i<2?'#ecaf91':'#efbc9c';
    oval(42.2,52.5,3.8,1.8,cheek,null,0,-.11);
    oval(65.7,51,2.6,1.55,cheek,null,0,-.11);
    if(glasses){
      line('M41.7 36.8Q45 34.4 49.7 36.2M59.4 35.7Q62.5 34.1 65.3 35.8',1.36);
    }else if(i===3){
      line('M42 39.6Q45.8 38 50.4 39.4M59.3 38Q62.8 36 65.6 37.8',1.72);
    }else{
      line('M42.7 39.6Q46.1 37.1 50.2 39M59.3 37.2Q62.2 35.5 65.2 37.6',1.45);
    }
    const gaze=glasses ? .7 : 0;
    oval(47.25,45+gaze,1.46,1.95,ink);
    oval(62.1,44.15+gaze,1.31,1.85,ink);
    mark('M55.4 47Q55.9 49 57.4 50.1Q58.5 51.3 55.5 51.8','#83533f',1.12);
    if(glasses){
      outline('M50.6 56.1Q55.3 57.6 60.1 55.4Q59 60.3 55.5 60.3Q52.4 60.3 50.6 56.1Z','#663e33',1.08);
      path('M53.5 59Q55.1 57.6 57.3 58.7Q55.9 60.6 53.5 59Z','#eaa38b');
    }else if(i===1){
      line('M50.3 56.3Q55.5 61.7 60.4 55.8',1.46);
    }else if(i===3){
      line('M51 56.2Q54 59.5 59.4 57',1.5);
    }else{
      line('M51.3 56.9Q55.6 60 59.6 56',1.5);
    }
    if(i===0||i===1){
      oval(32,56.8,2.05,2.05,white,ink,1.05);
      line('M46.5 44.1L44.8 43.4M61.7 43.6L60.3 42.6',.96)
    }
    if(i===0){
      outline('M31 44Q23 36 34 22Q58 5 69 29L72 41Q64 36 60 29L60 35Q53 32 51 26Q49 34 39 38L34 46Z',hair);
      mark('M31 36Q36 21 48 20M36 32Q41 25 45 24M58 22Q63 24 65 29','#747b70',1)
    }else if(i===1){
      outline('M32 44L29 40L28 29Q32 12 52 13Q68 15 70 36Q58 33 53 24Q50 33 35 38L35 46Z',hair);
      mark('M23 35Q26 17 47 16M25 37Q35 33 43 25M58 20Q66 24 67 30','#64726b',1.15);
      line('M38 36Q38.8 41 36.7 44 M51 26Q44 34 40 34',1)
    }else if(i===2){
      outline('M28 44Q17 43 20 35Q12 28 24 24Q21 16 32 16Q37 8 45 12Q52 5 60 13Q70 11 70 20Q80 25 71 32Q63 34 56 28Q49 34 42 30Q38 36 34 36L34 46Z',hair);
      mark('M25 31Q21 25 30 24M33 21Q36 14 43 18M48 18Q53 12 59 19M59 24Q67 27 66 21','#6c7873',1.45);
      // Leave room between the brows and the rims, especially on the far side.
      line('M32 44L39.5 45M53.4 44Q54.8 42.7 56.2 43.8',1.34);
      oval(46.45,45.1,6.97,6.68,'#fffdf718',ink,1.42,-.08);
      oval(61.9,44.3,5.78,6.25,'#fffdf718',ink,1.4,-.08);
    }else{
      outline('M33 45Q21 46 21 36C13 31 20 20 28 19Q35 8 53 13Q61 14 69 9L68 15L76 13Q75 29 58 30L61 26Q54 32 40 30Q40 38 35 45Z',hair);
      mark('M25 29Q26 21 41 20T65 17M26 34Q28 24 40 24M47 26Q62 25 68 20','#897266',1.2);
    }
  }
  const art=members.map((m,i)=>{
    const el=document.createElement('canvas');el.width=el.height=192;drawPortrait(el,i);return el
  });
  function drawTable(surface){
    const {c,path,oval,mark}=studio(surface,3);
    const edge='#5b5944',thin='#938569',sheet='#fffbee',deep='#466353';
    let seed=71;
    const rand=()=>{seed=(seed*16807)%2147483647;return seed/2147483647};
    oval(144,126,85,46,'#68562d12');
    oval(144,123,82,45,'#5342201f');
    path('M62 114A82 44 0 0 0 226 114L226 121A82 44 0 0 1 62 121Z','#cbb58d',edge,1.05);
    for(let a=.07;a<3.09;a+=.042){
      const x=144+82*Math.cos(a),y=115+44*Math.sin(a);
      mark('M'+x+' '+y+'l-1.8 5','#95805e',.67)
    }
    oval(144,114,82,44,'#e9dabb',edge,1.2);
    c.save();c.beginPath();c.ellipse(144,114,81,43,0,0,Math.PI*2);c.clip();
    for(let i=0;i<370;i++){
      const x=63+rand()*164,y=70+rand()*88,w=rand()*22,h=rand()*2-1;
      c.beginPath();c.moveTo(x,y);c.quadraticCurveTo(x+w*.6,y+h,x+w,y+h*.6);
      c.strokeStyle=i%3?'#88714426':'#fffdec70';c.lineWidth=.25+rand()*.55;c.stroke()
    }
    c.restore();
    oval(144,114,78.7,41.3,null,'#a79067',.54);
    function note(x,y,r,size=1,col='#8f6649'){
      c.save();c.translate(x,y);c.rotate(r);c.scale(size,size);
      path('M-12 -7L9 -8L13 6L-9 9Z','#7e653c44');
      path('M-13 -9L9 -9L12 6L-11 7Z',col,edge,.85);
      path('M-11 -10L8 -10L11 4L-10 5Z',sheet,edge,.77);
      mark('M-8 -7L4 -7M-7 -4L7 -4M-7 -2L3 -2M-6 1L5 1',thin,.6);
      mark('M-10 -9L-9 5',col,.8);c.restore()
    }
    function cup(x,y,s=1){
      c.save();c.translate(x,y);c.scale(s,s);
      oval(1,4.5,9.5,4.7,'#987e5044');
      oval(0,3,8.6,4.2,sheet,thin,.8);
      oval(6,-.2,3.3,2.7,null,edge,.96);
      path('M-5.8 -3L-4.6 2.3Q0 6 4.6 2.3L5.8 -3Z','#fffdef',edge,.9);
      oval(0,-3,5.8,3.2,sheet,edge,.9);oval(0,-2.6,4.6,2.15,'#765139');
      mark('M-3.5 -2.4Q-1 -4 1 -3.8','#ebca94',.68);c.restore()
    }
    note(107,96,-.4,.92,deep);note(186,127,.48,1.05,'#ae754d');
    note(116,140,.22,.84,deep);cup(88,121,.87);cup(188,99,.92);
    path('M156 87L164 82L170 88L161 94Z','#ffefb5',thin,.6);
    mark('M154 139L171 130',edge,2.5);mark('M154 138.6L170 130.2','#f0bd72',1.25);
    mark('M123 107L116 96',deep,2);mark('M121 105L115 96','#f7f3d1',.48);
    oval(143,122,15,5.5,'#a1845344');
    path('M135 109L137 121Q144 126 151 121L153 109Z','#f5eddc',edge,.96);
    mark('M138 114L139 119M141 115L141.5 120',thin,.65);
    oval(144,109,9,4,'#e7d3aa',edge,.95);oval(144,109,7.4,2.8,'#695c3c');
    function leaf(x,y,dx,dy,tint){
      c.save();c.translate(x,y);c.rotate(Math.atan2(dy,dx));
      const len=Math.hypot(dx,dy);
      c.scale(len/13,1);
      path('M0 0Q5 -7 13 0Q6 5 0 0Z',tint,deep,.72);
      mark('M-2 0L9 -0.4','#abc09a',.47);
      c.restore()
    }
    mark('M144 110Q151 95 154 93M144 111Q136 92 128 93M143 109Q146 93 143 89M142 108L130 101',deep,1);
    leaf(137,102,-14,-4,'#8ea17a');leaf(140,105,-6,-14,'#4e7259');
    leaf(143,99,2,-15,'#779568');leaf(138,96,-11,-6,'#6c8d65');
    leaf(148,102,12,-10,'#718f63');leaf(145,104,3,-12,'#3e654d');
    leaf(145,109,14,-8,'#87a178');leaf(144,108,-13,-4,'#567454')
  }
  function welcomeArt(surface){
    const {c,path,oval,mark}=studio(surface,3);
    const ink='#29332c',paper='#fffaea',green='#487461',orange='#b86d47',blue='#58768a',skin='#f8e5c9';
    const fill=(d,b,w=1.42)=>path(d,b,ink,w),line=(d,w=1.19)=>mark(d,ink,w);
    let seed=151;
    const random=()=>((seed=seed*16807%2147483647)/2147483647);
    function speaker(i,x,y,w,tilt){
      // Use the scene's pixel density directly, without resampling a small avatar.
      c.save();c.translate(x,y);c.scale(w/96,w/96);
      // The listeners turn slightly toward the person speaking.
      c.translate(48,70);
      c.rotate(tilt);
      c.translate(-48,-70);
      drawPortrait(surface,i,true);
      c.restore()
    }
    function leaf(x,y,dx,dy,col){
      c.save();c.translate(x,y);c.rotate(Math.atan2(dy,dx));c.scale(Math.hypot(dx,dy)/29,1);
      fill('M0 0Q10 -12 29 0Q10 11 0 0Z',col,.96);mark('M0 0Q8 -2 23 -.4',paper,.75);c.restore()
    }
    function tea(x,y,clr){
      c.save();c.translate(x,y);
      oval(1,5,13,4,'#80634044');
      oval(8,-2,5,4,null,ink,1.6);
      fill('M-8 -8L-7 3Q0 7 7 3L8 -8Z',clr,1.3);
      oval(0,-8,8,2.5,paper,ink,1.3);oval(0,-7.6,6,1.4,'#885537');
      mark('M-5 -4L-4 1',paper,1);c.restore()
    }
    function notebook(x,y,rot){
      c.save();c.translate(x,y);c.rotate(rot);
      fill('M-17 -6Q-11 -9 0 -6Q11 -10 18 -6L22 6Q16 4 0 9Q-10 6 -21 8Z',green,1);
      fill('M-16 -8Q-11 -10 0 -7Q10 -11 17 -8L21 4Q12 3 0 7Q-14 4 -19 6Z',paper,1.15);
      line('M0 -7V7M-13 -4L-4 -3M-14 -1L-4 0M-14 2L-7 3M4 -4L13 -5M4 -1L15 -2M4 2L11 1',.75);c.restore()
    }
    path('M38 142C28 108 47 69 86 65C116 63 111 7 174 7C215 7 220 34 260 28C318 16 352 86 326 135Z','#e6ebdb');
    oval(245,53,24,24,'#ebba85');
    path('M55 102Q104 39 151 77T237 78Q268 47 294 68T341 82L338 125H65Z','#c3d4bf');
    path('M81 109Q121 86 160 96T256 85Q279 68 330 77L341 130Z','#9bb19c');
    mark('M215 44L246 44Q255 38 264 40Q272 33 282 41L302 41M266 48L319 48','#fffdee',1.75);
    line('M318 33Q324 30 328 34Q330 29 335 29M290 17Q292 15 297 18Q300 14 303 15',1.1);
    for(let i=0;i<600;i++){
      const x=48+random()*271,y=20+random()*104;
      if(y>49&&Math.hypot((x-180)/1.9,y-98)<82)oval(x,y,random()*.7,.37,'#455c3840')
    }
    line('M324 141Q328 87 358 53M334 101Q346 84 370 81M326 122Q327 96 310 76M324 134Q341 103 362 108',1.5);
    leaf(352,63,11,-24,green);leaf(342,78,-2,-26,'#809975');leaf(345,90,27,-11,'#87a16f');leaf(332,107,23,-12,'#396451');
    leaf(328,122,20,-18,'#92a872');leaf(327,134,23,-10,'#6a8b62');leaf(320,93,-7,-28,'#658562');leaf(345,112,26,-5,'#507452');leaf(338,84,-13,-18,green);
    line('M39 131Q45 98 19 73M38 108Q33 91 52 81');
    leaf(31,90,-19,-17,'#638864');leaf(39,101,17,-21,green);leaf(40,115,-20,-15,'#91aa7c');leaf(34,96,-6,-27,'#829769');
    fill('M21 119Q35 116 52 119L47 149Q39 153 28 149Z','#c78658');
    line('M22 124Q34 129 51 124M27 133L30 144M31 135L33 146',1);
    fill('M312 130L345 130L341 157L318 157Z','#ede2ca');
    line('M314 135L343 135M318 141L320 151M322 141L324 152',1);
    fill('M132 132Q133 71 157 68L213 69Q229 71 232 127Z','#a18d70');
    fill('M163 79Q149 75 143 91L134 128H224Q221 88 204 81L199 83L200 86L169 88Z',blue);
    path('M158 75L203 74L201 88L165 91Z',blue);speaker(2,139,10,89,-.035);
    fill('M152 89Q152 107 170 110L191 111L190 125L145 123Q134 117 144 97',blue);
    fill('M211 86Q218 89 222 104L219 112L210 114L198 84',blue);
    line('M179 94L179 104M183 96L184 97M194 75L204 84M196 104L200 97',1.2);
    fill('M85 50C51 48 48 17 85 15C120 12 126 44 100 48L104 58L90 50Z',paper,1.4);
    [75,86,97].forEach(x=>oval(x,33,2.4,2.4,ink));
    fill('M228 29Q222 15 235 10Q249 5 262 12Q278 25 259 33Q249 37 241 34L229 41L232 32Z','#729478',1.24);
    mark('M237 19L257 19M237 25L249 25',paper,1.7);
    line('M121 56L132 60M124 45L134 53M135 43L139 50',1.6);
    fill('M56 159Q47 115 65 108L92 103L117 149L108 166Z','#b19972');
    fill('M257 163L270 111L298 102Q322 98 321 120L310 164Z','#9c8463');
    fill('M75 120Q57 129 59 166H132L119 121L116 119L84 129Z',green);
    path('M72 121L86 124L100 130L117 120L128 154L65 156Z',green);
    speaker(1,50,51,92,-.10);
    fill('M254 112L245 118L232 165L311 169Q314 124 296 116L285 111Z',orange);
    path('M239 154L246 125L261 120L289 118L301 143L302 158Z',orange);
    speaker(3,226,44,93,.105);
    fill('M54 172C42 95 337 95 327 172Z','#e8cf9f',1.55);
    c.save();c.clip(new Path2D('M54 172C42 95 337 95 327 172Z'));
    for(let i=0;i<155;i++){
      const x=48+random()*280,y=111+random()*60;
      mark('M'+x+' '+y+'q10 2 '+(11+random()*21)+' 0',i%2?'#8458214d':'#fffffc8c',.7)
    }c.restore();
    fill('M65 131Q71 124 76 123Q90 134 110 119Q123 117 133 134L145 107L159 112Q147 150 137 149Q129 151 118 142L116 147L81 153L66 141',green);
    line('M110 122L117 139M132 134L129 139M73 125L78 126M106 126L102 127M94 131Q104 129 109 125',1.05);
    // Open palm, with the thumb lower than the four fingertips.
    fill(`M146.1 107.5C144 104 144.8 102.8 141.2 98.1
      C138 94 141.2 92.5 144 95.1L146.8 97.6Q148 98.1 147.9 96.1
      L147.2 88.2C147 85.4 150.2 84.9 150.9 87.8L152.4 94.1
      L154 84.7C154.5 81.4 158.1 81.9 157.6 85.1L156.7 94.3
      L159.6 86.7C160.8 83.8 164 85 162.9 88.1L160.2 96.6
      L163.6 92.1C165.5 89.4 168.1 91.3 166.4 94.2L162.8 101
      C161 105.5 158 106.5 156.7 111.2Q150.6 110.3 146.1 107.5Z`,skin,1.16);
    path('M146.1 104Q151 108.2 157.6 107.7L156.3 110.5Q151 109.8 146.6 107.1Z','#edbc9c');
    line('M146.9 97.7Q150.4 99 150.4 103M154.4 99.2Q156.7 98 158.7 98.4',.9);
    line('M144.1 111Q149 114.7 156.7 116',1.05);
    fill('M74 132Q62 137 72 155Q82 167 124 153L121 141L94 143L91 133',green);
    oval(135.3,150,13.6,2.9,'#87623533');
    fill(`M121.5 142Q132.6 135.8 137 137.2Q144 138.7 147.8 145.5
      C149.7 148.6 146.2 149.5 143.6 146.9Q144.7 150.8 139.8 149.4
      Q139.6 151.9 135.4 150.8Q133.5 152.1 130.1 151.6L123.8 151.8Z`,skin,1.2);
    line('M136.9 141Q140 140.8 143.7 146.9M133.9 144Q137.7 143.9 139.8 149.4M131.2 147Q134.6 147 135.4 150.8',.94);
    line('M114 143L117 153M82 138L86 143',1.1);
    path('M237 121Q249 112 256 113L276 114L291 119L301 129L296 143L241 144Z',orange);
    path('M254 112Q266 115 277 111L272 144L257 145Z','#34312b');
    line('M254 112L245 120L251 122L247 125L258 137M278 112L286 121L279 122L282 125L274 137M249 138L248 128',1.2);
    fill('M297 125Q318 131 302 151Q286 157 254 151L256 138L279 138L279 128',orange);
    // Relaxed fingers beside the notebook.
    oval(242.1,147.2,13.2,3.7,'#87623533');
    fill(`M255.8 139Q252 138.1 247.2 135.5C241.7 132.5 237.9 134.9 234 136.1
      L227.8 138.9C225.4 140.3 226.6 142.8 229.2 142.2L234.2 141
      L232 142.8C230 145.1 232.8 146.7 236.2 145.3Q235.5 148.6 241.1 148
      Q242.7 150.5 248 149.6L254.3 149.5Z`,skin,1.2);
    line('M234.2 141Q237.4 139 240.4 139.3M236.2 145.3Q239.2 142.5 243.1 142.3M241.1 148Q242.9 146 246.1 145.8',.95);
    line('M263 139L261 151M280 138L289 140M298 149L301 146',1.3);
    fill('M250 117L241 112L233 97L222 101L226 120L237 135Q245 136 252 129L251 126',orange);
    // A raised index finger, three curled fingers and the thumb crossing the palm.
    fill(`M223 100.8Q222.4 98.7 219.4 96Q215.9 93.6 214.8 90.1
      Q213.9 87 217 87.1Q216.5 84.1 219.9 84.8Q219.4 82 222.6 82.5
      L220.7 75.5C219.9 72.2 223.2 71.5 224.3 74.4L228.8 85.4
      Q232.2 89.4 231.6 93.3L232.4 97.8Q228.6 99.8 223 100.8Z`,skin,1.17);
    path('M222.1 97.5Q226.9 97.3 231.3 94.5L231.8 97.4Q227.4 99.4 223.5 100.1Z','#edbc9c');
    line('M217 87.1L218.6 90.8Q219.6 93.6 216.7 93.1M219.9 84.8L221.5 89.3Q222.6 92.1 218.8 91.7M222.6 82.5L224.2 86M221.6 90.7Q224 91.2 224.5 89.3',.99);
    fill('M230.6 88.2Q229.4 84.8 226.9 85.2L222.8 86.5C220.2 87.7 221.4 90.7 226.7 89.2Q224.3 91.1 224.4 94.3',skin,1.03);
    line('M224.9 105Q229.7 104.4 234.5 102',1.08);

    // The middle participant's hand rests behind the cup.
    oval(201.2,116.7,13.2,2.3,'#87623533');
    fill('M188 109.9C194 105.8 200.4 104.2 205.7 108L212.6 114.1Q214 117.7 208.2 116.4Q208.1 119.4 203.8 118.1L195.3 118.8L188.6 116Z',skin,1.16);
    line('M200.6 109.5Q204 110.7 208.2 116.4M197.1 111.3Q200.3 112 203.9 117M193.6 113.3L197.6 115.5',.95);
    notebook(206,148,-.19);tea(166,143,'#faf5df');tea(199,126,'#f8f1d9');
    fill('M306 146L347 150L343 156L303 154Z',paper);
    fill('M302 154L342 157L345 164L297 161Z',green);
    fill('M308 139L341 142L347 150L306 146Z','#b87249');
    fill('M309 139L347 141L346 147L305 144Z',paper);
    line('M309 142L338 144M315 150L333 152M304 158L339 160',.8);
    mark('M148 162L176 155',ink,3);mark('M151 161L171 156','#e6b06b',1.35);
    mark('M216.8 69L213.5 64.2M222.5 68L223 61.4M228 70L232 65.6',ink,1.3)
  }
  const reuse=[[2,'#dcd8bd','#71664f'],[3,'#d1dfd3','#617b69'],[0,'#d5dfef','#567493'],[1,'#ead6c2','#b97058']];
  reuse.forEach(([id,tint,jacket])=>{
    const tmp=document.createElement('canvas');tmp.width=tmp.height=192;
    drawPortrait(tmp,id,false,{tint,jacket});
    const reversed=document.createElement('canvas');reversed.width=reversed.height=192;
    const cx=reversed.getContext('2d');cx.translate(192,0);cx.scale(-1,1);cx.drawImage(tmp,0,0);art.push(reversed)
  });

  function image(draw, w, h) {
    const canvas = document.createElement('canvas');
    canvas.width = w * 3;
    canvas.height = h * 3;
    draw(canvas);
    return canvas.toDataURL();
  }
  return {
    faces: art.map(c => c.toDataURL()),
    scene: image(welcomeArt, 380, 168),
    table: image(drawTable, 288, 232)
  };
})();
