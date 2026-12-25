// These scripts run locally. Model names in the walkthrough are captions, never connections.
const RoundtableExamples = (() => {
  function catalog(L) {
    const host = {
      face: 0, name: L('苏禾', 'Su He'), role: L('主持人', 'Host'),
      description: L('串联不同意见，梳理共识与分歧。', 'Connect ideas and clarify disagreements.')
    };
    const lin = {face: 1, name: L('林知夏', 'Lin')};
    const chen = {face: 2, name: L('陈砚', 'Chen')};
    const zhou = {face: 3, name: L('周遥', 'Zhou')};
    const say = (seat, time, content, quote) => ({seat, time, content, quote});
    const ask = (target, time, content, quote) => ({target, time, content, quote});

    return [
      {
        id: 'coffee', label: L('创业决策', 'Business'), icon: 'coffee', cohort: 1,
        title: L('我有 10 万元，值得开一家咖啡店吗？', 'I have 100,000 yuan. Should I open a coffee shop?'),
        panel: [
          {...host, caption: 'Qwen'},
          {...lin, role: L('创业者', 'Founder'), caption: 'Llama',
            description: L('观察车站客流，判断哪些人会成为常客。', 'Look at who might buy coffee regularly near the station.')},
          {...chen, role: L('财务分析师', 'Finance'), caption: 'DeepSeek',
            description: L('核算租金和经营成本，评估现金流风险。', 'Check rent, operating costs and cash flow.')},
          {...zhou, role: L('营销顾问', 'Marketing'), caption: 'Gemma',
            description: L('设计低成本试卖，验证购买和复购意愿。', 'Test demand and repeat purchases with a small pilot.')}
        ],
        sections: [
          {
            title: L('选址分歧', 'The location'),
            turns: [
              say(0, '09:00', L('预算是 10 万元。车站旁有个铺面，值得租下来开咖啡店吗？',
                'Should we open a coffee shop by the station?')),
              say(1, '09:01', L('**我会开。** 每天早上都有通勤族经过，他们有机会成为常客。',
                '**I’d open there.** Morning commuters could become regulars.')),
              say(2, '09:02', L('**我会再等等。** 从签约第一天起就要付租金，哪怕一杯咖啡也没卖出去。',
                '**I’d wait.** We owe rent from day one, even if we sell nothing.'), 1)
            ]
          },
          {
            title: L('现场追问', 'Follow-up'),
            turns: [
              say(3, '09:04', L('**先试试需求。** 少量试卖，看看有多少人愿意掏钱买一杯。',
                '**Let’s test demand.** Sell a small batch and see who pays for a cup.')),
              ask(3, '09:05', L('先开一家快闪店怎么样？', 'What if I ran a pop-up first?'), 0),
              say(3, '09:06', L('连续五个工作日，在早高峰出摊。发一张**集点卡**，就能看看有多少人会再来。',
                '**Try five weekday mornings.** Use stamp cards to count repeat buyers.'), 1)
            ]
          },
          {
            title: L('试卖计划', 'Pilot plan'),
            turns: [
              say(1, '09:08', L('我来记每天卖出的杯数，再单独记有多少顾客带着集点卡回来。', 'I’ll track cups sold each morning and count the customers who bring their cards back.')),
              say(2, '09:09', L('记得同时记录原料和人工成本。算完每天能剩下多少，再和正式开店的租金比较。', 'Track ingredients and labor too. Compare what’s left each day with the proposed rent.'), 0),
              say(0, '09:10', L('**先试卖，再考虑长租。** 五天后带上销量、复购和成本记录，再决定下一步。', '**Try a pop-up before signing a lease.** Review sales, repeat visits and costs after five days.'))
            ]
          }
        ],
        summary: [
          L('先在车站旁开咖啡快闪店，验证需求后再考虑签租约。', 'Try a coffee pop-up by the station before signing a lease.'),
          L('林知夏看好通勤客流，陈砚担心租金压力。经过车站的人有多少会反复购买，仍需验证。', 'Lin sees potential regulars in the morning rush. Chen points out that rent is due even when sales are slow. Repeat demand is still unknown.'),
          L('连续五个工作日早上试卖，用集点卡统计回头客。记录销量和成本，核对收入能否覆盖租金和其他开支。', 'Sell by the station for five weekday mornings. Track repeat buyers with stamp cards. Check whether sales would cover rent and other costs.')
        ]
      },
      {
        id: 'education', label: L('教育研讨', 'Education'), icon: 'book', cohort: 0,
        title: L('如何用一道阅读题训练批判性思维？', 'How can a reading question teach critical thinking?'),
        panel: [
          host,
          {...lin, role: L('小学语文教师', 'Teacher'),
            description: L('从真实的备课任务出发，关注老师能带走什么。', 'Start with everyday lesson planning and the needs of teachers.')},
          {...chen, role: L('教育研究者', 'Researcher'),
            description: L('审视教学假设，追问观点背后的证据。', 'Examine the evidence behind teaching assumptions.')},
          {...zhou, role: L('课程设计师', 'Course designer'),
            description: L('把不同意见转化为可以试教的课堂活动。', 'Turn different views into a practical classroom activity.')}
        ],
        sections: [
          {
            title: L('明确目标', 'The goal'),
            turns: [
              say(0, '14:00', L('这节入门课只有 45 分钟。面对第一次接触 AI 的老师，大家希望他们下课时能独立做成哪件事？',
                'We have 45 minutes with teachers who are new to AI. What should they be able to do on their own by the end?')),
              say(1, '14:02', L('我想让老师带着明天要讲的课文来，**离开时手里有一道愿意在课上用的题**。',
                'Bring a passage from tomorrow’s lesson and **leave with a question worth asking in class**.')),
              say(2, '14:04', L('我再加一个条件。老师要能说出**为什么选这道题，为什么舍弃另一道**。这样才看得出判断依据。',
                'I’d ask teachers to **explain why they chose one question and rejected another**. That reveals their reasoning.'), 1)
            ]
          },
          {
            title: L('观点交锋', 'The debate'),
            turns: [
              say(1, '14:06', L('我想从老师明天要上的课开始。**先用 AI 出三道阅读题**，再挑一道带回课堂。亲手做出点有用的东西，大家才愿意继续试。',
                '**Ask AI for three reading questions**, then pick one for tomorrow. Having something useful to take home will encourage teachers to keep experimenting.')),
              say(2, '14:08', L('我会先请老师挑错。原文只写了“小雨跑进教室”，AI 却问“小雨为什么迟到？” **跑进教室，就一定迟到了吗？**',
                'I would start by spotting a mistake. The passage says “Xiaoyu ran into class.” AI asked “Why was Xiaoyu late?” **How do we know she was late?**'), 0),
              say(3, '14:10', L('把两步合在一个练习里呢？**一位老师出题，另一位拿着原文找证据。** 再交换角色，改到两个人都愿意把题带进课堂。',
                'Let’s combine both steps. **One teacher writes a question and a partner checks it against the passage.** Swap roles and revise until both would use it in class.'))
            ]
          },
          {
            title: L('方案共创', 'Exercise'),
            turns: [
              say(0, '14:12', L('我们用同一篇短文试一轮。**第一步出题，第二步互审，最后一起改题。** 哪个环节最需要示范？',
                'Use the same passage. **Write a question, review it in pairs and revise together.** Which step needs a demonstration?')),
              say(3, '14:13', L('我来示范互审。把题目里的每个判断都画出来，再拿另一种颜色标出原文依据。**没有依据的地方先打问号。**',
                'I’ll model the review. Underline each claim and highlight its evidence in another color. **Mark unsupported claims with a question mark.**')),
              say(1, '14:15', L('我会把“为什么迟到”改成“**小雨为什么跑？请找出两种解释，看看哪种更有根据。**” 这样学生也能练习判断。',
                'I’d ask, “**Why might Xiaoyu be running? Find two explanations. Which one does the text support?**” Now students practice critical thinking too.'), 1)
            ]
          }
        ],
        summary: [
          L('用一篇老师明天要讲的课文，做出一道能带进课堂的题。老师还要能说明选题和改题的理由。', 'Use tomorrow’s reading to write a classroom question. Explain why it was chosen and how it was revised.'),
          L('林知夏主张先让老师体验出题。陈砚希望先识别题目中暗藏的假设。原文只说“小雨跑进教室”，没有说她迟到了。', 'Lin would start by writing questions. Chen would first check what the question assumes. The text says Xiaoyu ran into class. It never says she was late.'),
          L('按周遥的建议，两位老师交换角色，一人出题，一人回到原文核对依据，最后一起改题。', 'Try Zhou’s paired exercise. One teacher writes a question, the other checks the evidence, then they switch roles and revise together.')
        ]
      },
      {
        id: 'career', label: L('职业规划', 'Career'), icon: 'case', cohort: 3,
        title: L('做了三年运营，要不要转行做产品经理？', 'Should I move into product management?'),
        panel: [
          host,
          {face: 5, name: L('程言', 'Cheng'), role: L('产品经理', 'Product manager'),
            description: L('结合实际项目，说明产品经理每天要做的取舍。', 'Use real project decisions to explain the work of a product manager.')},
          {face: 6, name: L('许清', 'Xu'), role: L('招聘负责人', 'Recruiter'),
            description: L('从招聘角度评估经验能否迁移，指出还缺哪些证据。', 'Identify transferable skills and gaps in the candidate’s evidence.')},
          {face: 7, name: L('宋明月', 'Song'), role: L('职业教练', 'Career coach'),
            description: L('梳理转行动机，设计能在现岗位尝试的小项目。', 'Explore motivations and design a small experiment in the current role.')}
        ],
        sections: [
          {
            title: L('转行动机', 'Motivation'),
            turns: [
              say(0, '15:00', L('做运营三年后，最想换掉的工作是什么？最想留下的又是什么？', 'After three years in operations, which tasks would you give up and which would you keep?')),
              say(1, '15:02', L('如果最喜欢追问“新用户为什么注册到一半就走了”，可以试试产品工作。还得愿意决定**哪个问题先解决**。', 'If you enjoy asking why people leave halfway through signup, try product work. You also have to decide **which problem to solve first**.')),
              say(2, '15:04', L('面试时我会追问，当时有哪些可选方案？**为什么选这个方案，结果怎样？** 只说做过用户调研还不够。', 'I’d ask what options you considered, **why you chose one and what happened**. Show how research informed the decision.'), 1)
            ]
          },
          {
            title: L('能力验证', 'Evidence'),
            turns: [
              say(3, '15:06', L('在现岗位挑一个真实问题，和产品同事一起走一遍从发现问题到验证结果的过程。', 'Pick a problem in your current role. Work with a product colleague to investigate it and test a change.')),
              ask(3, '15:07', L('没有产品经理的头衔，怎么积累这段经历？', 'How can I get that experience without the job title?'), 0),
              say(3, '15:09', L('从注册流程开始。整理用户反馈，找出卡点，写下一页改进建议，请产品同事评审。', 'Start with signup. Review feedback, identify a point of friction and ask a product colleague to review a one-page proposal.'), 1)
            ]
          },
          {
            title: L('行动计划', 'Next steps'),
            turns: [
              say(1, '15:11', L('如果团队同意试改，先约定怎么衡量效果，比如对比调整前后的注册完成率。', 'If the team agrees to a trial, pick a measure first. Compare signup completion before and after the change.')),
              say(2, '15:12', L('把方案取舍、同事反馈和实际结果写进案例。没验证的部分清楚标出来。', 'Document the trade-offs, feedback and actual results. Flag what remains untested.'), 0),
              say(0, '15:14', L('**先做一次小项目。** 复盘自己是否喜欢这类工作，再和团队讨论内部转岗。', '**Try one small project.** Reflect on whether you enjoyed the work, then discuss an internal move.'))
            ]
          }
        ],
        summary: [
          L('先用一个注册流程改进项目体验产品工作，再评估是否转岗。', 'Test the fit with a small signup project before deciding on a transfer.'),
          L('程言看重理解用户问题的经验，许清希望看到取舍和效果的证据。还要确认自己是否喜欢做这些决定。', 'Cheng values experience with user problems. Xu wants evidence of decisions and results. Personal fit is still an open question.'),
          L('整理反馈，写一页方案，请产品同事评审。如获准试改，跟踪注册完成率，复盘后再决定是否申请转岗。', 'Review feedback and get a one-page proposal reviewed. If approved, track signup completion and reflect on the work before applying.')
        ]
      }
    ];
  }

  // Quotes refer to earlier turns in the same section, including the viewer's question.
  function replay(example, L) {
    const people = example.panel.map(({name, face, role}, i) => ({
      id: example.id + '-' + i, name, face, role, is_leader: i === 0
    }));
    const messages = example.sections.flatMap(({title, turns}, index) => {
      const section = example.id + '-' + index;
      return [
        {id: section, type: 'section_start', index, content: title},
        ...turns.map(({seat, time, content, target, quote}, i) => {
          const message = {
            id: section + '-' + i, index, time, content, section: title,
            quote_id: quote == null ? null : section + '-' + quote
          };
          if (target != null) {
            return {...message, type: 'user', target: people[target].id, status: 'answered'};
          }
          const person = people[seat];
          return {...message, type: 'agent', name: person.name, speakerId: person.id,
            isHost: person.is_leader, demoModel: example.panel[seat].caption};
        })
      ];
    });
    const headings = [L('已有共识', 'Agreement'), L('核心分歧', 'Open questions'), L('下一步', 'Next steps')];
    const summary = example.summary.map((line, i) => '## ' + headings[i] + '\n' + line).join('\n');
    return {people, messages, summary, agenda: {sections: example.sections.map(({title}) => ({title}))}};
  }

  return {catalog, replay};
})();

if (typeof module !== 'undefined') module.exports = RoundtableExamples;
