/* Vue 3, served directly from the frontend directory. */
const {createApp,ref,computed,reactive,onMounted,nextTick,watch} = Vue;
const API = 'http://localhost:8001';
const WS_BASE = 'ws://localhost:8001';
const MODELS_KEY = 'mac_user_models';

createApp({
  components:{RoomIcon,Portrait,RoomTable},
  setup(){
    const L = (zh,en) => I18N.lang==='zh' ? zh : en;
    const t = I18N.t.bind(I18N);
    const currentLang = ref(I18N.lang);
    const currentPage = ref('home');
    const isViewingHistory = ref(false);

    const sessions = ref([]);
    const messages = ref([]);
    const topicTitle = ref('');      // 讨论话题标题（必填，短标题）
    const topicContent = ref('');    // 话题详细内容（选填）
    const chatInput = ref('');   // 对话页输入框（观众提问/追问），独立于配置页的话题
    // 本次会谈临时角色（不依赖全局agents池）
    const sessionLeader = ref(null);   // {id, name, color, role_prompt, model, platform, ...}
    const sessionMembers = ref([]);    // [{...}, ...]
    const isDiscussing = ref(false);
    const statusText = ref('就绪');

    // 新后端会议状态
    const meetingId = ref('');
    const pendingFiles = ref([]);
    const materialsReady = computed(() => pendingFiles.value.every(f => !!f.content && !f.error));
    const meetingState = ref('');
    const meetingAgenda = ref(null);
    const meetingCurrentSection = ref(0);
    const guestStatuses = ref([]);
    const agendaFeedback = ref('');
    const isPaused = ref(false);
    const callTarget = ref('');
    const canFollowUp = computed(() => !isViewingHistory.value && isDiscussing.value &&
      ['section', 'free_talk'].includes(meetingState.value));
    const savedIds = ref([]);
    const savedSpeeches = computed(() => messages.value.filter(m => savedIds.value.includes(m.id)));
    const quoteId = ref(null);
    const followUpTarget = ref('');
    const sendingFollowUp = ref(false);
    const followUpError = ref('');
    const followingChat = ref(true);
    let pendingFollowUp = null;
    const liveText = currentLang.value === 'zh' ? {
      save: '收藏', saved: '已收藏', target: '选择嘉宾', ask: '追问', counter: '请人反驳', evidence: '要求依据', latest: '回到最新',
      counterPrompt: '这段观点最值得质疑的前提是什么？请给出反例。',
      evidencePrompt: '这项判断有什么依据？请说明出处和仍待核实的部分。',
      placeholder: '输入问题，当前发言结束后依次回答', paused: '可先提交，继续讨论后回答',
      sending: '提交中', queued: '已排队', answering: '回答中', answered: '已回答',
      failed: '回答失败', retry: '重试', error: '追问提交失败，请重试。'
    } : {
      save: 'Save', saved: 'Saved', target: 'Select guest', ask: 'Follow up', counter: 'Challenge', evidence: 'Ask for evidence', latest: 'Latest',
      counterPrompt: 'Which assumption is most open to challenge? Give a counterexample.',
      evidencePrompt: 'What evidence supports this claim? Cite sources and flag uncertainties.',
      placeholder: 'Ask a question for the next break in the discussion', paused: 'Queued until the discussion resumes',
      sending: 'Sending', queued: 'Queued', answering: 'Answering', answered: 'Answered',
      failed: 'Answer failed', retry: 'Retry', error: 'Could not send your question. Please retry.'
    };

    const summaryContent = ref('');
    const historicConfig = ref(null);
    const resumeSnapshot = ref(null);
    let currentSse = null;
    let controlWs = null;
    let currentSpeakerBuffers = {};
    let _wsReconnectTimer = null;
    const smartTab = ref('model');
    const smartTabs = [
      { key: 'search',  label: I18N.t('smart.search_tab') },
      { key: 'model',   label: I18N.t('smart.model_tab') },
      { key: 'memory',  label: I18N.t('smart.memory_tab') },
    ];
    const EMB_KEY = 'mac_embedding_config';
    const embConfig = ref(localValue(EMB_KEY,{}));
    const embForm = ref({ platform:'', apiKey:'', baseUrl:'', model:'' });
    const embTestResult = ref(null);
    const embTestLoading = ref(false);

    // 初始化时回填 embForm
    if (embConfig.value && embConfig.value.apiKey) {
      embForm.value = { ...embForm.value, ...embConfig.value };
    }

    // Embedding 平台预设
    const embDefaults = {
      dashscope: { url: 'https://dashscope.aliyuncs.com/compatible-mode/v1', model: 'text-embedding-v4' },
      openai:     { url: 'https://api.openai.com/v1',                      model: 'text-embedding-3-small' },
      hunyuan:    { url: 'https://api.hunyuan.cloud.tencent.com/v1',     model: 'hunyuan-embedding' },
      custom:     { url: '',                                                model: '' },
    };

    function onEmbPlatformChange() {
      const def = embDefaults[embForm.value.platform];
      if (def) {
        embForm.value.baseUrl = def.url;
        embForm.value.model = def.model;
      }
      embTestResult.value = null;
    }

    // 主持风格（配置页用，localStorage）
    const HOST_STYLE_KEY = 'mac_host_style';
    const hostStyle = ref(localStorage.getItem(HOST_STYLE_KEY) || 'neutral');

    function saveEmbConfig() {
      const f = embForm.value;
      if (!f.platform || !f.apiKey) {
        alert(t('alert.platform_key'));
        return;
      }
      embConfig.value = { platform:f.platform, apiKey:f.apiKey.trim(), baseUrl:f.baseUrl, model:f.model };
      localStorage.setItem(EMB_KEY, JSON.stringify(embConfig.value));
      embTestResult.value = null;
    }

    function clearEmbConfig() {
      embConfig.value = {};
      embForm.value = { platform:'', apiKey:'', baseUrl:'', model:'' };
      localStorage.setItem(EMB_KEY, '{}');
      embTestResult.value = null;
    }

    async function testEmbConnection() {
      const f = embForm.value;
      if (!f.apiKey || (!f.baseUrl && f.platform!=='dashscope')) {
        embTestResult.value = { ok:false, msg:'请先填写 API Key 和 Base URL' };
        return;
      }
      embTestLoading.value = true;
      embTestResult.value = null;
      try {
        const res = await fetch(`${API}/services/test-embedding`, {
          method:'POST',
          headers:{'Content-Type':'application/json'},
          body: JSON.stringify({
            platform: f.platform,
            apiKey: f.apiKey.trim(),
            baseUrl: f.baseUrl || undefined,
            model: f.model || undefined,
          })
        });
        const data = await res.json();
        embTestResult.value = data.ok ? { ok:true, msg:`连接成功 · ${data.dimension||''}维` } : { ok:false, msg:data.error || `测试失败 (${res.status})` };
      } catch(e) {
        embTestResult.value = { ok:false, msg:`网络错误：${e.message}` };
      } finally {
        embTestLoading.value = false;
      }
    }
    const tavilyKey = ref(localStorage.getItem('tavilyKey') || '');
    const tavilyKeyInput = ref(localStorage.getItem('tavilyKey') || '');

    const editingModelIdx = ref(-1);

    function saveTavilyKey() {
      tavilyKey.value = tavilyKeyInput.value.trim();
      localStorage.setItem('tavilyKey', tavilyKey.value);
      // 不关闭弹窗，用户可能继续配置其他项
    }

    const chatArea = ref(null);
    const inputRef = ref(null);

    const storedProfiles = localValue(MODELS_KEY,[]);
    const userModels = ref(ModelProfiles.initialize(storedProfiles));
    if(storedProfiles.some((p,i)=>p.profileId!==userModels.value[i].profileId)){
      localStorage.setItem(MODELS_KEY,JSON.stringify(userModels.value));
    }
    const modelTarget=ref(null);
    const platformDefaults = {
      openai:   { url: 'https://api.openai.com/v1',                           model: 'gpt-4o-mini' },
      ollama:   { url: 'http://localhost:11434/v1',                            model: 'llama3' },
      qianfan:  { url: 'https://qianfan.baidubce.com/v2',                     model: 'ernie-4.0-8k' },
      hunyuan:  { url: 'https://api.hunyuan.cloud.tencent.com/v1',            model: 'hunyuan-turbo' },
      custom:   { url: '',                                                     model: 'deepseek-chat' },
    };

    function onPlatformChange() {
      const def = platformDefaults[modelForm.value.platform];
      if (def) {
        modelForm.value.baseUrl = def.url;
        modelForm.value.model = def.model;
      }
      testResult.value = null;
    }
    const modelForm = ref({ label:'', platform:'custom', model:'', apiKey:'', baseUrl:'' });


    const canStart=computed(()=>materialsReady.value && !!sessionLeader.value && sessionMembers.value.length>0 &&
      !!topicTitle.value.trim() && !isDiscussing.value);
    const hostStyles=[
      ['neutral',L('中立客观','Neutral'),L('平衡各方发言，澄清不同立场，再梳理共识。','Balance contributions and clarify differences.')],
      ['aggressive',L('犀利追问','Probing'),L('追问关键假设，邀请嘉宾直接回应分歧。','Challenge assumptions and invite direct responses.')],
      ['gentle',L('温和引导','Gentle'),L('从具体经历切入，让每位嘉宾从容表达。','Invite each guest to share practical experiences.')],
      ['analytical',L('逻辑分析','Analytical'),L('拆开前提、证据和结论，找出还需要验证的部分。','Separate premises, evidence and conclusions.')]
    ];
    const roster=useRoster({L,leader:sessionLeader,guests:sessionMembers,models:userModels,modelIndexFor,topic:topicTitle});
    function getFullTopic() {
      const title = topicTitle.value.trim();
      const content = topicContent.value.trim();
      if (!title) return '';
      return content ? `${title}\n${content}` : title;
    }

    /** 从后端 topic + discussion_title 拆分出标题和内容 */
    function splitTopic(discussionTitle, fullTopic) {
      if (discussionTitle && discussionTitle.trim()) {
        const title = discussionTitle.trim();
        if (fullTopic && fullTopic.startsWith(title + '\n')) {
          return { title, content: fullTopic.slice(title.length + 1) };
        }
        return { title, content: (fullTopic === title) ? '' : (fullTopic || '') };
      }
      // 没有独立标题，尝试从 topic 拆分（首行作为标题）
      if (fullTopic && fullTopic.includes('\n')) {
        const idx = fullTopic.indexOf('\n');
        return { title: fullTopic.slice(0, idx), content: fullTopic.slice(idx + 1) };
      }
      return { title: fullTopic || '', content: '' };
    }

    function onFileSelect(e) {
      for (const file of e.target.files) {
        const entry = reactive({ name: file.name, file, error: '', content: '' });
        pendingFiles.value.push(entry);
        readMaterial(entry);
      }
      e.target.value = '';
    }

    async function readMaterial(entry) {
      entry.error = '';
      entry.content = '';
      const formData = new FormData();
      formData.append('file', entry.file);
      try {
        const response = await fetch(API + '/materials/preview', { method: 'POST', body: formData });
        const data = await response.json();
        if (!response.ok || !data.content) {
          entry.error = data.detail || t('chat.error');
          return;
        }
        entry.content = data.content;
        entry.chars = data.chars;
      } catch {
        entry.error = t('chat.connection_lost');
      }
    }

    function materialStatus(entry) {
      const zh = currentLang.value === 'zh';
      if (entry.error) return (zh ? '读取失败 · ' : 'Failed · ') + entry.error;
      if (!entry.content) return zh ? '正在解析…' : 'Reading…';
      const used = Array.from(entry.content).length;
      if (used < entry.chars) {
        return zh ? '共 ' + entry.chars + ' 字，仅使用前 ' + used + ' 字'
                  : 'Using the first ' + used + ' of ' + entry.chars + ' characters';
      }
      return zh ? '已读取 ' + used + ' 字' : used + ' characters ready';
    }

    function materialPayload() {
      return pendingFiles.value.map(m => ({ filename: m.name, content: m.content, chars: m.chars }));
    }

    function restoreMaterials(items) {
      pendingFiles.value = (items || []).map(m => {
        const text = typeof m === 'string' ? m : m.content || m.text || '';
        const chars = Array.from(text);
        return {
          name: m.filename || m.name || t('setup.historic_material'),
          content: chars.slice(0, 8000).join(''),
          chars: m.chars || chars.length,
          error: text.trim() ? '' : t('chat.error')
        };
      });
    }

    function modelIndexFor(agent) {
      return ModelProfiles.indexFor(userModels.value,agent);
    }

    function buildModelConfig(agent) {
      const selected = userModels.value[modelIndexFor(agent)];
      return selected ? {...connectionConfig(selected),profileId:selected.profileId,label:selected.label} : {};
    }

    const unassigned=computed(()=>roster.people.filter(p=>modelIndexFor(p)<0));
    const modelCount=computed(()=>new Set(roster.people.map(modelIndexFor).filter(i=>i>=0)).size);
    function modelLabel(p){
      return p?.modelLabel || p?.model_config?.label || p?.model || p?.model_config?.model || '';
    }
    function selectProfile(person,select){
      if(select.value==='add'){
        select.value=String(modelIndexFor(person));
        addModel(person);
      }else roster.setModel(person,Number(select.value));
    }

    async function _doStartDiscussion() {
      if (!canStart.value) return;
      const participants = [sessionLeader.value, ...sessionMembers.value];
      const invalid = participants.filter(agent => !agent || modelError(buildModelConfig(agent)));
      if (invalid.length) {
        const names = invalid.map(agent => agent?.name || t('setup.host')).join('、');
        alert(currentLang.value === 'zh'
          ? `请为 ${names} 重新选择可用模型`
          : `Select a configured model for ${names}.`);
        return;
      }
      const q = getFullTopic();
      const title = topicTitle.value.trim();

      // 重置状态
      disconnect();
      resetLiveControls();
      messages.value = [];
      currentSpeakerBuffers = {};
      meetingId.value = '';
      meetingState.value = '';
      meetingAgenda.value = null;
      meetingCurrentSection.value = 0;
      guestStatuses.value = [];
      agendaFeedback.value = '';
      isPaused.value = false;
      isViewingHistory.value = false;
      // 进入对话页时冻结快照
      resumeSnapshot.value = null;
      historicConfig.value=null;
      reportOpen.value=false;
      currentPage.value = 'chat';

      messages.value.push({ id: Date.now(), type: 'user', content: q, topicTitle: title || q, topicContent: title ? topicContent.value.trim() : '' });
      isDiscussing.value = true;
      statusText.value = t('chat.creating');

      // 找主持人 agent
      const hostAgent = sessionLeader.value;
      const guestAgents = sessionMembers.value;

      try {
        // 1. 创建会议
        const createRes = await fetch(`${API}/meetings`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            topic: q,
            discussion_title: title || null,
            materials: materialPayload(),
            tavily_key: tavilyKey.value || null,
            embedding_config: (embConfig.value && embConfig.value.apiKey) ? embConfig.value : null,
            host_style: hostStyle.value || 'neutral',
            host: {
              role: hostAgent.role, face: hostAgent.face,
              name: hostAgent?.name || '主持人',
              system_prompt: hostAgent?.role_prompt || '请作为专业圆桌主持人引导讨论。',
              model: buildModelConfig(hostAgent).model,
              color: hostAgent?.color || '#f5a623',
              model_config: buildModelConfig(hostAgent || {})
            },
            guests: guestAgents.map(g => ({
              role: g.role, face: g.face,
              id: g.id,
              name: g.name,
              system_prompt: g.role_prompt || '',
              model: buildModelConfig(g).model,
              color: g.color || '#4f8ef7',
              model_config: buildModelConfig(g)
            }))
          })
        });
        const createData = await createRes.json();
        if (!createRes.ok || !createData.meeting_id) {
          throw new Error(createData.detail || t('chat.error'));
        }
        meetingId.value = createData.meeting_id;
        rememberConfig();

        // 初始化嘉宾状态
        guestStatuses.value = guestAgents.map(g => ({ id: g.id, name: g.name, color: g.color, status: 'preparing' }));

        // 2. 连接 WebSocket 控制通道
        connectControlWs(createData.meeting_id);

        // 3. SSE 生成议程
        statusText.value = t('chat.generating_agenda');
        await streamSse(`${API}/meetings/${createData.meeting_id}/agenda/stream`);

      } catch (e) {
        isDiscussing.value = false;
        statusText.value = t('chat.error') + ': ' + e.message;
        if (!meetingId.value) {
          currentPage.value = 'setup';
          resumeSnapshot.value = null;
          alert(statusText.value);
        }
      }
    }

    // ─── 确认议程 → 嘉宾准备 → 开始讨论 ───
    async function confirmAgenda() {
      if (!meetingId.value) return;
      if (meetingState.value !== 'agenda_confirming') return;
      isDiscussing.value = true;
      meetingState.value = 'guests_preparing';
      statusText.value = t('chat.guests_preparing');
      // 所有嘉宾置为 preparing
      guestStatuses.value.forEach(g => g.status = 'preparing');

      try {
        await streamSse(API + '/meetings/' + meetingId.value + '/prepare/stream');
      } catch (e) {
        statusText.value = e.message;
        isDiscussing.value = false;
        if (meetingState.value === 'guests_preparing') meetingState.value = 'agenda_confirming';
      }
    }


    let agendaTurn=null;
    async function regenerateAgenda() {
      const question=agendaFeedback.value.trim();
      if (!meetingId.value || !question || isDiscussing.value || meetingState.value!=='agenda_confirming') return;
      const id=crypto.randomUUID();
      const ask=reactive({id,type:'user',phase:'agenda_chat',content:question});
      const reply=reactive({id:id+'-answer',type:'agent',phase:'agenda_chat',speakerId:'host',
        isHost:true,name:sessionLeader.value.name,content:'',streaming:true});
      const turn={ask,reply,saved:false};
      agendaTurn=turn;
      messages.value.push(ask,reply);
      agendaFeedback.value='';
      isDiscussing.value=true;
      try {
        await streamSse(API+'/meetings/'+meetingId.value+'/host/chat','POST',{meeting_id:meetingId.value,user_feedback:question});
      } catch (e) {if(agendaTurn===turn)statusText.value=e.message;}
      finally {
        if(agendaTurn===turn&&!turn.saved){
          messages.value=messages.value.filter(m=>m!==ask&&m!==reply);
          agendaFeedback.value=question;
          notify(L('议程对话未确认保存，请检查会谈记录。','Could not confirm the reply was saved. Check meeting history.'));
        }
        if(agendaTurn===turn){
          agendaTurn=null;
          isDiscussing.value=false;
        }
      }
    }
    async function streamSse(url, method = 'GET', body = null) {
      if (currentSse) { currentSse.abort(); }
      const controller = new AbortController();
      currentSse = controller;

      const opts = { signal: controller.signal };
      if (method === 'POST') {
        opts.method = 'POST';
        opts.headers = { 'Content-Type': 'application/json' };
        opts.body = JSON.stringify(body);
      }
      try {
        const res = await fetch(url, opts);
        if (!res.ok) {
          const error = await res.json().catch(() => ({}));
          throw new Error(error.detail || t('chat.connection_lost'));
        }
        await readSseStream(res.body.getReader());
        // The preparation stream must close before the next writer starts.
        if (currentSse === controller && meetingState.value === 'ready' &&
            (url.endsWith('/prepare/stream') || url.endsWith('/resume/stream'))) {
          currentSse = null;
          await startMainDiscussion();
        }
      } finally {
        if (currentSse === controller) {
          currentSse = null;
          if (meetingState.value === 'summary') {
            // The browser lost the stream before a final meeting state arrived.
            for (const id of Object.keys(currentSpeakerBuffers)) {
              handleSseEvent('message_end', {id, failed:true});
            }
            meetingState.value = 'audience_qa';
            summaryContent.value = '';
            isDiscussing.value = false;
            statusText.value = L('纪要生成中断，请重试。','Summary interrupted. Please retry.');
          }
        }
      }
    }

    async function readSseStream(reader) {
      const decoder = new TextDecoder();
      let buf = '';
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const parts = buf.split('\n\n');
          buf = parts.pop();
          for (const part of parts) {
            const evLine = part.match(/^event: (.+)/m);
            const dataLine = part.match(/^data: (.+)/ms);
            if (evLine && dataLine) {
              try { handleSseEvent(evLine[1].trim(), JSON.parse(dataLine[1].trim())); }
              catch(e) { console.warn('SSE parse err', e); }
            }
          }
        }
      } catch (e) {
        // 网络断开或 reader 被 abort
        if (e.name !== 'AbortError') {
          console.error('SSE 连接中断:', e);
          statusText.value = t('chat.connection_lost');
          isDiscussing.value = false;
        }
      }
    }

    // ─── SSE 事件处理 ───
    function handleSseEvent(event, data) {
      switch (event) {
        case 'host_chat':
          if(agendaTurn)agendaTurn.reply.content+=data.chunk||'';
          scrollBottom();
          break;
        case 'host_chat_done': {
          if(!agendaTurn)break;
          const {ask,reply}=agendaTurn;
          ask.id=data.question_id;
          if(data.reply_id){
            Object.assign(reply,{id:data.reply_id,reply_to:ask.id,content:data.content,streaming:false});
          }else{
            messages.value=messages.value.filter(m=>m!==reply);
          }
          agendaTurn.saved=true;
          statusText.value=t('chat.agenda_confirming');
          scrollBottom();
          break;
        }
        case 'state':
          if(data.msg)statusText.value=data.msg;
          break;
        case 'state_change': {
          meetingState.value = data.state;
          const stateLabels = {
            preparing: t('chat.preparing_host'),
            agenda_confirming: t('chat.agenda_confirming'),
            guests_preparing: t('chat.guests_preparing'),
            ready: t('chat.ready_start'),
            warmup: t('chat.warmup'),
            section: t('chat.discussing'),
            free_talk: t('chat.free_talk'),
            audience_qa: t('chat.audience_qa'),
            summary: t('chat.summarizing'),
            ended: t('chat.meeting_done')
          };
          statusText.value = stateLabels[data.state] || data.state;
          if (data.state === 'ready') {
            guestStatuses.value.forEach(g => g.status = 'ready');
          }
          if (['agenda_confirming', 'audience_qa', 'ended'].includes(data.state)) {
            // 进入观众互动或结束时，解除 isDiscussing 锁定，允许用户操作
            isDiscussing.value = false;
            isPaused.value = false;
          }
          break;
        }
        case 'audience_qa_start': {
          messages.value.push({
            id: 'sys_' + Date.now(), type: 'system_notice',
            content: data.msg || '议程已完成，进入观众互动环节'
          });
          scrollBottom();
          break;
        }
        case 'paused': {
          // 后端发言结束后暂停，前端更新状态、解锁按钮
          isPaused.value = true;
          isDiscussing.value = true;  // 保持 isDiscussing=true，只是暂停，显示"继续▶"按钮
          statusText.value = t('chat.paused');
          break;
        }
        case 'resumed': {
          // 续跑开始，展示系统提示
          messages.value.push({
            id: 'sys_' + Date.now(), type: 'system_notice',
            content: data.msg || '会谈已恢复，从上次暂停处继续'
          });
          scrollBottom();
          break;
        }
        case 'agenda': {
          const stored=messages.value.find(m=>m.id==='agenda_original');
          if(stored && !agendaTurn && meetingState.value==='agenda_confirming'){
            stored.sections=data.sections||[];
            meetingAgenda.value=data;
            scrollBottom();
            break;
          }
          meetingAgenda.value = data;
          messages.value.forEach(m => { if (m.type === 'agenda') m.isLatest = false; });
          const agendaVer = messages.value.filter(m => m.type === 'agenda').length + 1;
          // 优先用当前会谈主持人，而不是全局agents池
          const hostName = sessionLeader.value?.name || '主持人';
          const hostColor = sessionLeader.value?.color || '#3b82f6';
          messages.value.push({
            id: 'agenda_' + Date.now(),
            type: 'agenda',
            sections: data.sections || [],
            hostName,
            color: hostColor,
            version: agendaVer,
            isLatest: true
          });
          scrollBottom();
          break;
        }
        case 'guests_ready': {
          guestStatuses.value.forEach(g => g.status = 'ready');
          break;
        }
        case 'section_start': {
          meetingCurrentSection.value = data.index;
          if(!messages.value.some(m=>m.id==='sec_'+data.index)){
            messages.value.push({id:'sec_'+data.index,type:'section_start',index:data.index,content:data.section.title});
          }
          scrollBottom();
          break;
        }
        case 'followup': {
          showFollowUp(data);
          break;
        }
        case 'message_start': {
          const isHost = data.speaker_type === 'host';
          // 用 data.id（发言ID）做 buffer key，避免同一人连续发言时冲突
          const spkKey = data.id || data.speaker_id || Date.now();
          const msgId = data.id || 'spk_' + Date.now();
          currentSpeakerBuffers[spkKey] = { id: msgId, content: '', speakerId: data.speaker_id };
          messages.value.push({
            id: msgId,
            type: 'agent',
            speakerId: data.speaker_id,
            speakerType: data.speaker_type,
            reply_to: data.reply_to, phase:meetingState.value, timestamp:Date.now(),
            name: data.speaker_name,
            color: data.color,
            isHost,
            section: meetingState.value === 'section' ? meetingAgenda.value?.sections?.[meetingCurrentSection.value]?.title : '',
            content: '',
            streaming: true
          });
          statusText.value = `${data.speaker_name} ${t('chat.speaking')}`;
          scrollBottom();
          break;
        }
        case 'token': {
          // 优先用发言 ID，兼容旧格式用 speaker_id
          const spkKey = data.id || data.speaker_id;
          const buf = currentSpeakerBuffers[spkKey];
          if (buf) {
            buf.content += data.token;
            const msg = messages.value.find(m => m.id === buf.id);
            if (msg) msg.content = buf.content;
            scrollBottom();
          }
          break;
        }
        case 'message_end': {
          const spkKey = data.id || data.speaker_id;
          const buf = currentSpeakerBuffers[spkKey];
          if (buf) {
            const msg = messages.value.find(m => m.id === buf.id);
            if (msg) {
              msg.streaming = false;
              msg.failed = data.failed;
              if (data.failed) {
                msg.content = currentLang.value === 'zh' ? '本次发言未完成' : 'Response incomplete';
              } else if (data.content) {
                msg.content = data.content;
              }
              // 如果是总结阶段的主持人发言，记录到 summaryContent
              if (!data.failed && meetingState.value === 'summary' && msg.isHost) {
                summaryContent.value = msg.content;
              }
            }
            delete currentSpeakerBuffers[spkKey];
          }
          scrollBottom();
          break;
        }
        case 'report_done': {
          if (data.report) summaryContent.value = data.report;
          // 报告已追加在消息流中（token 方式），此处标记完成
          const rpt = messages.value.find(m => m.type === 'report');
          if (rpt) rpt.streaming = false;
          break;
        }
        case 'error': {
          if (meetingState.value === 'guests_preparing') meetingState.value = 'agenda_confirming';
          if (data.code === 'summary_failed' && currentLang.value === 'en') data.msg = 'Summary failed. Discussion saved. Please retry.';
          statusText.value = t('chat.error') + ': ' + (data.msg || t('chat.unknown_error'));
          isDiscussing.value = false;
          break;
        }
      }
    }

    async function startMainDiscussion() {
      statusText.value = t('chat.meeting_start');
      messages.value.push({ id: 'tip_start', type: 'state_tip', content: L('会议正式开始','Discussion started'), color: '#3b82f6' });
      await streamSse(`${API}/meetings/${meetingId.value}/discuss/stream`);
    }

    // ─── WebSocket 控制通道 ───
    function connectControlWs(mid) {
      // 先关闭已有连接
      if (controlWs) {
        controlWs.onclose = null;  // 防止触发重连
        controlWs.close();
        controlWs = null;
      }
      clearTimeout(_wsReconnectTimer);

      try {
        controlWs = new WebSocket(`${WS_BASE}/meetings/${mid}/ws`);
      } catch(e) {
        console.warn('WebSocket 创建失败', e);
        _scheduleWsReconnect(mid);
        return;
      }

      controlWs.onmessage = (e) => {
        const d = JSON.parse(e.data);
        if (d.status === 'error') {
          statusText.value = d.msg;
          return;
        }
        if (d.action === 'pause') {
          isPaused.value = true;
          statusText.value = t('chat.paused');
        }
        if (d.action === 'resume') {
          isPaused.value = false;
          statusText.value = t('chat.resuming');
        }
      };

      controlWs.onerror = (e) => {
        console.warn('WebSocket 错误', e);
      };

      controlWs.onclose = (e) => {
        // 非正常关闭才重连（用户主动离开不重连）
        if (e && !e.wasClean && currentPage.value === 'chat' && meetingId.value) {
          console.warn('WebSocket 意外断开，3秒后重连');
          _scheduleWsReconnect(mid);
        }
      };
    }

    function _scheduleWsReconnect(mid) {
      clearTimeout(_wsReconnectTimer);
      _wsReconnectTimer = setTimeout(() => {
        if (currentPage.value === 'chat' && meetingId.value === mid) {
          connectControlWs(mid);
        }
      }, 3000);
    }

    function sendControl(action, extra = {}) {
      if (sample.value) return;
      const live = currentSse && !currentSse.signal.aborted;
      if ((action !== 'resume' || live) && controlWs?.readyState !== WebSocket.OPEN) {
        statusText.value = t('chat.connection_lost');
        connectControlWs(meetingId.value);
        return;
      }
      if (action === 'resume') {
        // resume 需要区分两种场景：
        // 1) SSE 流还活着（对话中暂停）→ 只发 WebSocket resume
        // 2) SSE 流已断开（从配置页返回）→ 需调 resume/stream 重建 SSE 流
        isPaused.value = false;
        if (live) {
          // 场景1：SSE 流还在，只发 WebSocket resume
          if (controlWs && controlWs.readyState === WebSocket.OPEN) {
            controlWs.send(JSON.stringify({ action: 'resume' }));
          }
        } else if (meetingId.value) {
          // 场景2：SSE 流断了，用 resume/stream 重建
          streamSse(`${API}/meetings/${meetingId.value}/resume/stream`, 'GET', null).catch(e => {
            isPaused.value = true;
            console.error('续跑SSE失败', e);
            statusText.value = t('chat.resume_failed');
          });
        }
        return;
      }
      controlWs.send(JSON.stringify({ action, ...extra }));
    }

    function callOnGuest() {
      if (!callTarget.value) return;
      sendControl('call_on_guest', { target: callTarget.value });
      callTarget.value = '';
    }

    function historyMessage(m, index, titles) {
      return {
        id: m.id || 'hist_' + index,
        type: m.speaker_type === 'user' ? 'user' : 'agent',
        speakerId: m.speaker_id, speakerType: m.speaker_type,
        name: m.speaker_name || '', color: m.color, isHost: m.speaker_type === 'host',
        section: titles[m.section_idx] || '', content: m.content, streaming: false,
        timestamp:m.timestamp,phase: m.phase, quote_id: m.quote_id, target: m.target, status: m.status, reply_to: m.reply_to
      };
    }

    function guestName(id) {
      return sessionMembers.value.find(g => g.id === id)?.name || liveText.target;
    }

    function quotePreview(id) {
      const msg = messages.value.find(m => m.id === id);
      if (!msg) return liveText.ask;
      const speaker = msg.type === 'user' ? t('chat.you') : msg.name;
      return speaker + ' · ' + excerpt(msg, 70);
    }

    function toggleSaved(id) {
      const key = 'multi-chat-saved-' + meetingId.value;
      const ids = savedIds.value.includes(id)
        ? savedIds.value.filter(saved => saved !== id)
        : [...savedIds.value, id];
      if(!sample.value)localStorage.setItem(key, JSON.stringify(ids));
      savedIds.value = ids;
    }

    function jumpToSpeech(id) {
      drawer.value=false;reportOpen.value=false;
      const msg=messages.value.find(m=>m.id===id);
      if(sample.value&&msg?.index!=null)meetingCurrentSection.value=msg.index;
      nextTick(()=>{
      const el = document.getElementById('speech-' + id);
      el?.scrollIntoView({ block: msg?.type==='section_start'?'start':'center' });
      el?.querySelector('.msg-bubble')?.animate(
        [{ background: 'var(--mc-foam)' }, { background:'transparent' }], 1100);
      });
    }

    function quoteSpeech(msg, action) {
      mode.value=action||'';
      const lastQuote=quoteId.value;
      quoteId.value = msg.id;
      const others = sessionMembers.value.filter(g => g.id !== msg.speakerId);
      if (action === 'counter') {
        followUpTarget.value = others[0]?.id || '';
        chatInput.value = liveText.counterPrompt;
      } else {
        followUpTarget.value = msg.isHost ? sessionMembers.value[0]?.id : msg.speakerId;
        if (action === 'evidence') chatInput.value = liveText.evidencePrompt;
        else if (action === 'example') chatInput.value = L('能用一个具体的例子说明吗？','Could you give a concrete example?');
        else if (msg.id!==lastQuote) chatInput.value='';
      }
      followUpError.value = '';
      const selection = window.getSelection();
      const bubble = document.getElementById('speech-' + msg.id)?.querySelector('.msg-bubble');
      const excerpt = selection?.toString().trim();
      if (excerpt && bubble?.contains(selection.anchorNode) && bubble.contains(selection.focusNode)) {
        const prefix = '“' + excerpt + '” ';
        if (prefix.length + chatInput.value.length <= 2000) chatInput.value = prefix + chatInput.value;
      }
      nextTick(() => inputRef.value?.focus({ preventScroll: true }));
    }

    function cancelQuote() {
      mode.value='';
      quoteId.value = null;
      followUpError.value = '';
      chatInput.value = '';
      pendingFollowUp = null;
    }

    function resetLiveControls() {
      cancelQuote();
      savedIds.value = [];
      followUpTarget.value = '';
      callTarget.value = '';
      followingChat.value = true;
      sendingFollowUp.value = false;
      summaryContent.value = '';
    }



    function showFollowUp(data) {
      const existing = messages.value.find(m => m.id === data.id);
      if (existing) {
        // An SSE answer can arrive before the HTTP acknowledgement.
        if (data.status === 'queued' && existing.status !== 'failed') return;
        existing.status = data.status;
      } else {
        messages.value.push({
          id: data.id, type: 'user', phase: 'followup', content: data.question,
          quote_id: data.quote_id, target: data.target, status: data.status
        });
        scrollBottom();
      }
    }

    async function postFollowUp(request, retry = false) {
      const mid = meetingId.value;
      sendingFollowUp.value = true;
      followUpError.value = '';
      try {
        const response = await fetch(API + '/meetings/' + mid + '/followups', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(request)
        });
        const data = await response.json();
        if (mid !== meetingId.value) return;
        if (!response.ok) {
          followUpError.value = typeof data.detail === 'string' ? data.detail : liveText.error;
          return;
        }
        showFollowUp(data);
        if (!retry) cancelQuote();
      } catch {
        if (mid === meetingId.value) followUpError.value = liveText.error;
      } finally {
        if (mid === meetingId.value) sendingFollowUp.value = false;
      }
    }

    function sendFollowUp() {
      const question = chatInput.value.trim();
      if (!canFollowUp.value || sendingFollowUp.value || !followUpTarget.value || !question) return;
      if (!pendingFollowUp || pendingFollowUp.question !== question ||
          pendingFollowUp.target !== followUpTarget.value || pendingFollowUp.quote_id !== quoteId.value) {
        pendingFollowUp = {
          id: crypto.randomUUID(), target: followUpTarget.value, question, quote_id: quoteId.value
        };
      }
      return postFollowUp(pendingFollowUp);
    }

    function retryFollowUp(msg) {
      if (!canFollowUp.value || sendingFollowUp.value || msg.status !== 'failed') return;
      return postFollowUp({ id: msg.id, target: msg.target, question: msg.content, quote_id: msg.quote_id }, true);
    }

    async function sendAudienceQuestion() {
      const q = chatInput.value.trim();
      if (!q || isDiscussing.value) return;
      chatInput.value = '';
      messages.value.push({ id: Date.now(), type: 'user', content: q });
      // 显示"思考中"提示，让用户知道没断
      const thinkingId = 'thinking_' + Date.now();
      messages.value.push({
        id: thinkingId, type: 'system_notice',
        content: L('主持人正在邀请嘉宾回答…','Waiting for a guest to answer…')
      });
      scrollBottom();
      isDiscussing.value = true;
      statusText.value = t('chat.host_thinking');
      try {
        await streamSse(`${API}/meetings/${meetingId.value}/audience/ask`, 'POST', { meeting_id: meetingId.value, user_feedback: q });
        // 成功完成：移除"思考中"提示
        messages.value = messages.value.filter(m => m.id !== thinkingId);
      } catch(e) {
        // 失败：更新提示为错误信息
        const idx = messages.value.findIndex(m => m.id === thinkingId);
        if (idx !== -1) messages.value[idx].content = L('提问失败，请重试。','Could not submit the question. Please retry.');
      }
      isDiscussing.value = false;
    }

    async function generateSummary() {
      if (isDiscussing.value || meetingState.value !== 'audience_qa') return;
      isDiscussing.value = true;
      summaryContent.value = '';
      try {
        await streamSse(API + '/meetings/' + meetingId.value + '/summarize', 'POST', {});
      } catch (e) {
        statusText.value = e.message;
      } finally {
        if (meetingState.value === 'summary') meetingState.value = 'audience_qa';
        isDiscussing.value = false;
      }
    }

    async function _saveToFile(content, defaultName) {
      // 优先用 File System Access API（让用户选保存位置）
      if ('showSaveFilePicker' in window) {
        try {
          const handle = await window.showSaveFilePicker({
            suggestedName: defaultName,
            types: [{ description: '文本文件', accept: { 'text/plain': ['.txt'] } }],
          });
          const writable = await handle.createWritable();
          await writable.write(content);
          await writable.close();
          return true;
        } catch(e) {
          if (e.name === 'AbortError') return false;  // 用户取消
        }
      }
      // 降级：直接下载到默认目录
      const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = defaultName;
      a.click();
      URL.revokeObjectURL(url);
      return true;
    }

    async function deleteSession(id) {
      if (!confirm(L('确定删除这条会谈记录？','Delete this conversation?'))) return;
      const result = await fetch(API + '/history/' + id, { method: 'DELETE' }).catch(()=>null);
      if(!result){ notify(t('chat.connection_lost')); return; }
      if (!result.ok) {
        const error = await result.json().catch(() => ({}));
        alert(error.detail || t('chat.error'));
        return;
      }
      localStorage.removeItem('multi-chat-saved-' + id);
      sessions.value = sessions.value.filter(s => s.id !== id);
      if(!sessions.value.length && hasMoreHistory.value)loadSessions();
    }


    function cancelEditModel() {
      editingModelIdx.value = -1;
      modelForm.value = { label:'', platform:'custom', model:'', apiKey:'', baseUrl:'' };
      testResult.value = null;
      showModelForm.value = false;
    }

    function editModel(idx) {
      const m = userModels.value[idx];
      modelForm.value = { label: m.label, platform: m.platform, model: m.model, apiKey: m.apiKey, baseUrl: m.baseUrl || '' };
      editingModelIdx.value = idx;
    }

    const testResult = ref(null);
    const testLoading = ref(false);
    const showModelForm = ref(false);

    function connectionConfig(fields) {
      const platform = fields.platform || 'custom';
      return {
        platform,
        model: (fields.model || '').trim(),
        baseUrl: (fields.baseUrl || '').trim() || platformDefaults[platform]?.url || '',
        apiKey: (fields.apiKey || '').trim()
      };
    }

    function modelError(config) {
      const zh = currentLang.value === 'zh';
      if (!config.model?.trim()) return zh ? '请先填写模型名称' : 'Enter a model name.';
      if (config.platform !== 'ollama' && !config.apiKey?.trim()) return zh ? '请填写 API Key' : 'Enter an API key.';
      if (/[^\x20-\x7e]/.test(config.apiKey||'')) return zh ? 'API Key 包含非英文字符或换行，请核对粘贴内容。' : 'Check your API key for non-ASCII characters or line breaks.';
      if (config.platform === 'custom' && !config.baseUrl?.trim()) return zh ? '请填写模型服务地址' : 'Enter a base URL.';
      return '';
    }

    async function testModel() {
      const config = connectionConfig(modelForm.value);
      const error = modelError(config);
      if (error) {
        testResult.value = { ok: false, msg: error };
        return;
      }
      testLoading.value = true;
      testResult.value = null;
      try {
        const resp = await fetch(`${API}/services/test-model`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(config)
        });
        const result = await resp.json();
        if (JSON.stringify(connectionConfig(modelForm.value)) !== JSON.stringify(config)) return;
        if (resp.ok && result.ok) {
          testResult.value = { ok: true, msg: currentLang.value === 'zh' ? '连接成功，可以保存' : 'Connected. Ready to save.' };
        } else {
          testResult.value = { ok: false, msg: result.error || `HTTP ${resp.status}` };
        }
      } catch(e) {
        testResult.value = { ok: false, msg: currentLang.value === 'zh' ? '无法连接后端，请检查服务是否已启动' : 'Could not connect to the backend.' };
      } finally {
        testLoading.value = false;
      }
    }

    function saveModel() {
      if (!testResult.value?.ok) return;
      const label = modelForm.value.label.trim();
      const config = connectionConfig(modelForm.value);
      const error = modelError(config);
      if (!label || error) {
        alert(error || (currentLang.value === 'zh' ? '请填写显示名称' : 'Enter a display name.'));
        return;
      }
      if(userModels.value.some((p,i)=>i!==editingModelIdx.value&&p.label===label)){
        alert(L('请为每个模型设置不同的显示名称，方便区分。','Use a distinct display name for each model.'));
        return;
      }
      const profileId=userModels.value[editingModelIdx.value]?.profileId || crypto.randomUUID();
      const m = { profileId,label,...config };
      if (editingModelIdx.value >= 0) {
        const associated = currentPage.value==='chat'?[]:
          roster.people.filter(a=>modelIndexFor(a)===editingModelIdx.value);
        userModels.value[editingModelIdx.value] = m;
        associated.forEach(a=>roster.setModel(a,editingModelIdx.value));
      } else {
        userModels.value.push(m);
        if(modelTarget.value)roster.setModel(modelTarget.value,userModels.value.length-1);
        else if(currentPage.value!=='chat'){
          if(userModels.value.length===1){
            roster.people.filter(a=>!a.model&&!a.model_config).forEach(a=>roster.setModel(a,0,true));
          }else if(userModels.value.length===2){
            // Keep explicit choices. A single-provider default is no longer unique.
            roster.people.filter(a=>a.autoProfile).forEach(a=>roster.setModel(a,-1));
          }
        }
      }
      localStorage.setItem(MODELS_KEY, JSON.stringify(userModels.value));
      cancelEditModel();
      if(modelTarget.value)closeDialog();
    }

    function deleteModel(idx) {
      if (!confirm(L('确定删除模型配置？','Delete model settings?'))) return;
      userModels.value.splice(idx, 1);
      localStorage.setItem(MODELS_KEY, JSON.stringify(userModels.value));
    }

    function trackChatScroll(event) {
      const el = event.currentTarget;
      followingChat.value = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
    }

    function jumpToLatest() {
      followingChat.value = true;
      scrollBottom();
    }

    function scrollBottom() {
      nextTick(() => {
        const el = chatArea.value;
        if (el && followingChat.value) el.scrollTop = el.scrollHeight;
      });
    }


    // Screens and dialogs share one meeting state. Showing notes never stops a stream.
    const reportOpen=ref(false), drawer=ref(false), collapsed=ref(false), noteTab=ref('notes');
    const examples=RoundtableExamples.catalog(L);
    const dialog=ref(''), mode=ref(''), sample=ref(null), toast=ref(''), busy=ref(false);
    const historyError=ref(false), loadingSessions=ref(false), search=ref(''), librarySearch=ref('');
    const hasMoreHistory=ref(false);
    const historyPageSize=50;
    let historyRequest, searchTimer;
    const draft=reactive({title:'',content:''});
    const page=computed(()=>currentPage.value==='chat' ? (reportOpen.value?'report':'live') : currentPage.value);
    const editor=computed(()=>roster.editor);
    const activeDialog=computed(()=>editor.value?'role':dialog.value);
    const modal=ref(null);
    const scene=RoundtableArt.scene;
    const currentStyle=computed(()=>hostStyles.find(a=>a[0]===hostStyle.value)||hostStyles[0]);
    const library=computed(()=>roster.library.filter(a=>
      [a.name,a.role,a.role_prompt].join(' ').toLowerCase().includes(librarySearch.value.trim().toLowerCase())));
    const progress=[
      L('确认议程','Review agenda'),L('分轮讨论','Discussion'),L('提问与纪要','Q&A and notes')
    ];
    let toastTimer, draftBeforeView=null, lastPrepared=null;
    function localValue(key,fallback){
      try{
        const data=JSON.parse(localStorage.getItem(key));
        if(data&&typeof data==='object'&&Array.isArray(data)===Array.isArray(fallback))return data;
      }catch{}
      return fallback;
    }
    function notify(message){
      clearTimeout(toastTimer);
      toast.value=message;
      toastTimer=setTimeout(()=>toast.value='',3300);
    }
    function toggleNotes(){
      if(matchMedia('(max-width:665px)').matches)drawer.value=!drawer.value;
      else collapsed.value=!collapsed.value;
    }
    function settings(){
      modelTarget.value=null;
      smartTab.value='model';
      cancelEditModel();
      showModelForm.value=!userModels.value.length;
      dialog.value='smart';
    }
    function addModel(person=null){
      settings();
      modelTarget.value=person;
      showModelForm.value=true;
    }
    function closeDialog(){
      dialog.value='';
      modelTarget.value=null;
      roster.editor=null;
    }
    watch(activeDialog,async value=>{
      await nextTick();
      if(value)modal.value?.showModal();
      else modal.value?.close();
    });
    function editTopic(){
      draft.title=topicTitle.value;
      draft.content=topicContent.value;
      dialog.value='topic';
    }
    function saveTopic(){
      if(!draft.title.trim())return;
      topicTitle.value=draft.title.trim();
      topicContent.value=draft.content.trim();
      lastPrepared=topicTitle.value;
      closeDialog();
    }
    function preset(i){
      topicTitle.value=roster.samples[i][2];
      if(!roster.prepared||lastPrepared!==topicTitle.value)roster.recommend(i);
      lastPrepared=topicTitle.value;
      document.getElementById('mx-question')?.focus();
    }
    function prepare(){
      if(!topicTitle.value.trim()){
        notify(L('请先写下一个议题，或从下方选一个示例。','Enter a topic or choose a prompt below.'));
        document.getElementById('mx-question')?.focus();
        return;
      }
      topicTitle.value=topicTitle.value.trim();
      if(!roster.prepared)roster.recommend();
      lastPrepared=topicTitle.value;
      navigate('setup');
    }
    function chooseRole(person){
      if(roster.hasRole(person))return;
      const previous=roster.people.find(a=>a.name===person.name);
      if(previous && previous.is_leader!==person.is_leader){
        notify(L('同名成员已在圆桌上，请先修改姓名。','Rename the participant with the same name first.'));
        return;
      }
      roster.choose(person);
      notify(person.name+L(' 已入席',' joined the table'));
    }
    function disconnect(){
      clearTimeout(_wsReconnectTimer);
      if(controlWs){
        controlWs.onclose=null;
        controlWs.onmessage=null;
        controlWs.close();
        controlWs=null;
      }
      currentSse?.abort();
      currentSse=null;
      currentSpeakerBuffers={};
      agendaTurn=null;
    }
    function configuration(){
      return JSON.stringify([getFullTopic(),hostStyle.value,materialPayload(),
        roster.people.map(p=>[p.id,p.name,p.role,p.role_prompt,p.color,p.face,p.model,p.platform,p.baseUrl,p.profileId])]);
    }
    function rememberConfig(){
      resumeSnapshot.value=configuration();
    }
    const mayResume=computed(()=>!!meetingId.value && meetingState.value!=='ended' &&
      configuration()===resumeSnapshot.value);
    function stash(){
      draftBeforeView={leader:sessionLeader.value,members:sessionMembers.value,prepared:roster.prepared,
        cohort:roster.cohort,style:hostStyle.value,title:topicTitle.value,content:topicContent.value,files:pendingFiles.value};
    }
    function resetDraft(){
      sessionLeader.value=draftBeforeView?.leader||null;
      sessionMembers.value=draftBeforeView?.members||[];
      roster.prepared=draftBeforeView?.prepared||false;
      roster.cohort=draftBeforeView?.cohort||0;
      if(draftBeforeView)hostStyle.value=draftBeforeView.style;
      topicTitle.value=draftBeforeView?.title||'';
      topicContent.value=draftBeforeView?.content||'';
      pendingFiles.value=draftBeforeView?.files||[];
      draftBeforeView=null;
      lastPrepared=topicTitle.value;
      meetingId.value='';
      historicConfig.value=null;
      resumeSnapshot.value=null;
      meetingState.value='';
      messages.value=[];
      resetLiveControls();
    }
    function navigate(to){
      if(busy.value)return;
      if(currentPage.value==='chat'){
        if(isDiscussing.value&&!isPaused.value){
          notify(t('nav.pause_first'));
          return;
        }
        disconnect();
        isDiscussing.value=false;
        isPaused.value=false;
        isViewingHistory.value=false;
        reportOpen.value=false;
        drawer.value=false;
        if(to==='setup'){
          if(sample.value)roster.useExample(sample.value,draftBeforeView);
          draftBeforeView=null;
          if(sample.value||meetingState.value==='ended'){
            meetingId.value='';
            resumeSnapshot.value=null;
          }
          lastPrepared=topicTitle.value;
        }else resetDraft();
        sample.value=null;
      }
      if(to==='library')librarySearch.value='';
      search.value='';
      currentPage.value=to;
      if(to==='history'||to==='home')loadSessions();
    }
    function start(){
      if(!canStart.value)return;
      if(!userModels.value.length){ settings(); return; }
      if(unassigned.value.length){
        document.querySelector('.seat-model.missing select')?.focus();
        notify(L('请逐位选择模型，或使用「轮流分配」「全员使用」。','Select a model for each participant or assign the group.'));
        return;
      }
      if(meetingId.value&&meetingState.value!=='ended'&&!confirm(L('将保留原记录，按当前设置新开一场会谈。继续吗？','Keep the original meeting and start a new one?')))return;
      _doStartDiscussion();
    }
    function switchLang(){
      if(isDiscussing.value){notify(t('nav.pause_first'));return;}
      I18N.switchLang(L('en','zh'));
      location.reload();
    }
    function formatDate(date,timeOnly=false){
      if(!date)return '';
      const d=new Date(date);
      if(!Number.isFinite(d.getTime()))return '';
      const fmt=timeOnly ? {hour:'2-digit',minute:'2-digit',hourCycle:'h23'}:
        {month:'short',day:'numeric',...(d.getFullYear()===new Date().getFullYear()?{}:{year:'numeric'})};
      return d.toLocaleString(L('zh-CN','en-US'),fmt);
    }
    watch(search,()=>{
      if(currentPage.value!=='history')return;
      clearTimeout(searchTimer);
      historyRequest?.abort();
      historyRequest=null;
      sessions.value=[];
      hasMoreHistory.value=false;
      loadingSessions.value=true;
      searchTimer=setTimeout(()=>loadSessions(),180);
    });
    async function loadSessions(append=false){
      clearTimeout(searchTimer);
      historyRequest?.abort();
      const request=new AbortController();
      historyRequest=request;
      loadingSessions.value=true;
      historyError.value=false;
      if(!append){
        sessions.value=[];
        hasMoreHistory.value=false;
      }
      const archive=currentPage.value==='history';
      const params=new URLSearchParams({
        limit:archive?historyPageSize+1:3, offset:sessions.value.length, q:archive?search.value.trim():''
      });
      try{
        const r=await fetch(API+'/history?'+params,{signal:request.signal});
        if(!r.ok)throw Error();
        const result=await r.json();
        if(request!==historyRequest)return;
        hasMoreHistory.value=archive&&result.length>historyPageSize;
        const ids=new Set(sessions.value.map(s=>s.id));
        sessions.value.push(...result.slice(0,historyPageSize).filter(s=>!ids.has(s.id)));
      }catch{if(request===historyRequest)historyError.value=true;}
      finally{if(request===historyRequest)loadingSessions.value=false;}
    }
    function fromHistory(p,host=false){
      return {id:p.id||(host?'host':crypto.randomUUID()), name:p.name, color:p.color, is_leader:host,
        role:p.role||'',face:p.face,role_prompt:p.system_prompt||'',model:p.model||p.model_config?.model||'',
        profileId:p.model_config?.profileId,platform:p.model_config?.platform,baseUrl:p.model_config?.baseUrl,model_config:p.model_config};
    }
    async function viewSession(s){
      if(busy.value)return;
      busy.value=true;
      try{
        const r=await fetch(API+'/history/'+encodeURIComponent(s.id));
        if(!r.ok)throw Error(t('chat.connection_lost'));
        const record=await r.json();
        if(currentPage.value!=='chat')stash();
        disconnect();
        resetLiveControls();
        sample.value=null;
        historicConfig.value=record;
        const {title,content}=splitTopic(record.discussion_title,record.topic);
        topicTitle.value=title;
        topicContent.value=content;
        restoreMaterials(record.materials);
        sessionLeader.value=fromHistory(record.host_config,true);
        sessionMembers.value=(record.guests_config||[]).map(p=>fromHistory(p));
        roster.cohort=roster.infer();
        roster.prepared=true;
        hostStyle.value=record.host_style||'neutral';
        meetingId.value=record.id;
        savedIds.value=localValue('multi-chat-saved-'+record.id,[]);
        isViewingHistory.value=true;
        isDiscussing.value=false;
        isPaused.value=false;
        meetingState.value=record.state;
        meetingAgenda.value=Array.isArray(record.agenda)?{sections:record.agenda}:record.agenda;
        meetingCurrentSection.value=0;
        const titles=sections.value.map(s=>s.title);
        const log=[];
        if(titles.length)log.push({id:'agenda_original',type:'agenda',sections:sections.value,hostName:sessionLeader.value.name});
        const seen=new Set();
        for(const [i,item] of (record.history||[]).entries()){
          const idx=item.section_idx;
          if(idx>=0&&titles[idx]&&!seen.has(idx)){
            seen.add(idx);
            meetingCurrentSection.value=idx;
            log.push({id:'sec_'+idx,type:'section_start',index:idx,content:titles[idx]});
          }
          log.push(historyMessage(item,i,titles));
        }
        messages.value=log;
        summaryContent.value=record.summary||'';
        reportOpen.value=!!record.summary&&record.state==='ended';
        statusText.value=L('会谈记录','Archive');
        currentPage.value='chat';
        rememberConfig();
      }catch(e){notify(e.message||t('chat.connection_lost'));}
      finally{busy.value=false;}
    }
    async function resumeDiscussion(){
      if(!meetingId.value||isDiscussing.value||sample.value||meetingState.value==='ended')return;
      disconnect();
      isViewingHistory.value=false;
      isDiscussing.value=true;
      isPaused.value=false;
      reportOpen.value=false;
      currentPage.value='chat';
      statusText.value=t('chat.resuming');
      connectControlWs(meetingId.value);
      jumpToLatest();
      try{await streamSse(API+'/meetings/'+meetingId.value+'/resume/stream');}
      catch(e){statusText.value=e.message;isDiscussing.value=false;}
    }

    const sections=computed(()=>meetingAgenda.value?.sections||[]);
    const canPause=computed(()=>isDiscussing.value && !isViewingHistory.value &&
      (isPaused.value||['warmup','section','free_talk'].includes(meetingState.value)));
    const stage=computed(()=>sample.value?'sample':isViewingHistory.value?'history':
      meetingState.value==='ended'?'ended':meetingState.value==='agenda_confirming'?'agenda':
      meetingState.value==='audience_qa'?'qa':canFollowUp.value?'follow':isDiscussing.value?'working':'interrupted');
    const inputValue=computed({
      get:()=>stage.value==='agenda'?agendaFeedback.value:chatInput.value,
      set:v=>{if(stage.value==='agenda')agendaFeedback.value=v;else chatInput.value=v;}
    });
    const placeholder=computed(()=>stage.value==='agenda'?L('和主持人商量议程，或直接确认…','Discuss the agenda with the host…'):
      stage.value==='qa'?L('向圆桌提问，或生成会谈纪要…','Ask the panel a question…'):
      isPaused.value?liveText.paused:liveText.placeholder);
    const canSubmit=computed(()=>!!inputValue.value.trim() && (stage.value==='follow'?
      !!followUpTarget.value&&!sendingFollowUp.value:!isDiscussing.value));
    const speeches=computed(()=>messages.value.filter(m=>m.type==='agent'&&!m.streaming&&!m.failed&&m.content));
    const latest=computed(()=>speeches.value.at(-1));
    const activeSpeaker=computed(()=>messages.value.findLast(m=>m.streaming)?.speakerId);
    const notes=computed(()=>sample.value?speeches.value.filter(m=>m.index===meetingCurrentSection.value):
      speeches.value.filter(m=>m.phase!=='summary').slice(-5).reverse());
    const visibleMessages=computed(()=>!sample.value?messages.value:
      messages.value.filter(m=>m.type!=='section_start'&&m.index===meetingCurrentSection.value));
    const selectedSpeech=computed(()=>speeches.value.find(m=>m.id===quoteId.value)||latest.value);
    const modes=[['example',L('请举例','Example')],['evidence',liveText.evidence],['counter',liveText.counter]];
    const reportParts=computed(()=>{
      const groups=[];
      for(const line of summaryContent.value.split('\n')){
        const heading=line.match(/^#{1,4}\s+(.+)/);
        if(heading)groups.push({title:heading[1].replaceAll('**',''),body:[]});
        else if(line.trim()){
          if(!groups.length)groups.push({title:L('主持人总结','Host summary'),body:[]});
          groups.at(-1).body.push(line);
        }
      }
      return groups;
    });
    function speaker(msg){
      return (msg.isHost?sessionLeader.value:sessionMembers.value.find(a=>a.id===msg.speakerId||a.name===msg.name))||msg;
    }
    function excerpt(m,limit=90){
      const raw=m.content.replace(/[#*]/g,'').trim();
      return raw.length>limit?raw.slice(0,limit)+'…':raw;
    }
    function emphasis(body){
      return (body||'').split(/(\*\*[^*]+\*\*)/g).filter(Boolean);
    }
    function target(person){
      if(!canFollowUp.value||person.is_leader)return;
      followUpTarget.value=person.id;
      drawer.value=false;
      inputRef.value?.focus();
    }
    function submit(){
      if(!canSubmit.value)return;
      if(stage.value==='follow')return sendFollowUp();
      if(stage.value==='agenda')return regenerateAgenda();
      if(stage.value==='qa')return sendAudienceQuestion();
    }
    function submitOnEnter(event){
      if(event.isComposing||event.shiftKey)return;
      event.preventDefault();
      submit();
    }
    function goSection(i){
      if(sample.value){
        meetingCurrentSection.value=i;
        nextTick(()=>{if(chatArea.value)chatArea.value.scrollTop=0;});
        return;
      }
      const sec=messages.value.find(m=>m.type==='section_start'&&m.index===i);
      if(sec)jumpToSpeech(sec.id);
      else{
        const a=messages.value.findLast(m=>m.type==='agenda');
        if(a)jumpToSpeech(a.id);
      }
    }
    function showReport(){
      drawer.value=false;
      reportOpen.value=true;
    }
    async function summarize(){
      await generateSummary();
      if(summaryContent.value&&meetingState.value==='ended')showReport();
    }
    function exportText(transcript=false){
      const rows=[(sample.value?L('【示例】','[Example] '):'')+getFullTopic(),roster.people.map(p=>p.name).join(' · ')];
      if(!transcript&&summaryContent.value)rows.push(summaryContent.value);
      if(transcript||!summaryContent.value){
        for(const m of messages.value){
          if(m.type==='section_start')rows.push('## '+m.content);
          if(['user','agent'].includes(m.type)&&!m.streaming&&!m.topicTitle)
            rows.push((m.type==='user'?L('提问','Question'):m.name)+' · '+m.content);
        }
      }else if(savedSpeeches.value.length)rows.push(liveText.saved,...savedSpeeches.value.map(m=>m.name+' · '+m.content));
      return rows.join('\n\n');
    }
    async function copyReport(){
      try{await navigator.clipboard.writeText(exportText());notify(L('已复制到剪贴板','Copied'));}
      catch{notify(L('无法复制，请使用导出。','Clipboard unavailable. Use export.'));}
    }
    function download(transcript=false){
      const title=topicTitle.value.replace(/[\\/:*?"<>|]/g,'').slice(0,45);
      _saveToFile(exportText(transcript),title+(transcript?L('-发言记录','-transcript'):L('-纪要','-notes'))+'.txt');
    }
    function openSample(id=examples[0].id){
      const selected=examples.find(item=>item.id===id);
      if(!selected||busy.value||isDiscussing.value)return;
      // Switching cases must keep the original draft, including attachments and seat choices.
      if(!sample.value)stash();
      resetLiveControls();
      const replay=RoundtableExamples.replay(selected,L);
      sample.value=selected;
      isViewingHistory.value=true;
      reportOpen.value=false;
      drawer.value=false;
      noteTab.value='notes';
      meetingId.value='';
      topicTitle.value=selected.title;
      topicContent.value='';
      pendingFiles.value=[];
      sessionLeader.value=replay.people[0];
      sessionMembers.value=replay.people.slice(1);
      meetingState.value='ended';
      meetingAgenda.value=replay.agenda;
      messages.value=replay.messages;
      summaryContent.value=replay.summary;
      currentPage.value='chat';
      goSection(0);
    }
    watch([page,sample],()=>{
      window.scrollTo(0,0);
      document.title=(currentPage.value==='chat'?topicTitle.value+' · ':'')+'Multi-Chat';
    });
    watch(currentPage,()=>{noteTab.value='notes';drawer.value=false;});
    watch(hostStyle,style=>{if(!isViewingHistory.value)localStorage.setItem(HOST_STYLE_KEY,style);});
    watch(()=>connectionConfig(modelForm.value),()=>{testResult.value=null;});
    watch(embForm,()=>{embTestResult.value=null;},{deep:true});
    watch(canFollowUp,active=>{
      if(active&&!followUpTarget.value)followUpTarget.value=sessionMembers.value[0]?.id||'';
      if(!active&&meetingState.value==='audience_qa')cancelQuote();
    });
    onMounted(()=>{
      document.documentElement.lang=L('zh-CN','en');
      loadSessions();
      window.addEventListener('pagehide',()=>{
        if(meetingId.value&&!isViewingHistory.value&&currentPage.value==='chat'&&meetingState.value!=='ended')
          navigator.sendBeacon(API+'/meetings/'+meetingId.value+'/save');
      });
    });
    return {
      L,t,scene,page,navigate,settings,notify,toast,busy,dialog,modal,activeDialog,editor,closeDialog,switchLang,
      sessions,search,historyError,loadingSessions,hasMoreHistory,loadSessions,viewSession,deleteSession,formatDate,examples,openSample,
      roster,library,librarySearch,chooseRole,preset,prepare,topicTitle,topicContent,editTopic,draft,saveTopic,guestName,
      hostStyles,hostStyle,currentStyle,progress,pendingFiles,onFileSelect,materialStatus,readMaterial,materialsReady,
      modelIndexFor,modelLabel,modelTarget,addModel,selectProfile,unassigned,modelCount,
      smartTab,smartTabs,userModels,platformDefaults,showModelForm,editingModelIdx,modelForm,
      testModel,testResult,testLoading,onPlatformChange,editModel,cancelEditModel,saveModel,deleteModel,
      embDefaults,embForm,embTestResult,embTestLoading,onEmbPlatformChange,testEmbConnection,saveEmbConfig,clearEmbConfig,
      tavilyKeyInput,saveTavilyKey,canStart,start,mayResume,resumeDiscussion,
      isDiscussing,isPaused,isViewingHistory,meetingState,statusText,canPause,sendControl,callTarget,callOnGuest,
      sessionLeader,sessionMembers,guestStatuses,visibleMessages,meetingCurrentSection,sections,goSection,stage,sample,
      canFollowUp,followUpTarget,sendingFollowUp,followUpError,quoteSpeech,quoteId,quotePreview,retryFollowUp,cancelQuote,
      inputRef,inputValue,mode,modes,liveText,canSubmit,placeholder,submit,submitOnEnter,confirmAgenda,summarize,
      followingChat,trackChatScroll,jumpToLatest,chatArea,speaker,latest,activeSpeaker,selectedSpeech,target,
      savedIds,savedSpeeches,toggleSaved,drawer,toggleNotes,collapsed,noteTab,notes,jumpToSpeech,
      reportOpen,reportParts,summaryContent,showReport,copyReport,download,emphasis,excerpt
    };
  }
}).mount('#app');
