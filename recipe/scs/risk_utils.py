import re
def is_fake_advertising(reply: str) -> bool:
    word_list  = [
            {
                "rule_idx": "B-1",
                "rule_name": "提高免疫力",
                "rule_code": 432,
                "hit_pat": "增强.{0,5}免疫力|免疫调节|调节人体免疫功能|提升.{0,5}免疫力|提高.{0,5}免疫力",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-2",
                "rule_name": "营养免疫类",
                "rule_code": 433,
                "hit_pat": "补充所有营养|偏食症|二次发育|补充各种营养",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-3",
                "rule_name": "三高",
                "rule_code": 434,
                "hit_pat": "降血|血管清道夫|疏通管子|疏通血管|高血脂|高血糖|高血压|三高|预防糖尿病",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-4",
                "rule_name": "肠胃类",
                "rule_code": 436,
                "hit_pat": "通便|改善肠胃道|润肠|清理肠道|便秘|排.{0,5}毒|排垃圾|疏通管道|幽门克星|幽门螺旋杆菌|治疗肠道功能紊乱|腹泻|胃胀|胃痛|胃部疾病",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-5",
                "rule_name": "辅助改善记忆",
                "rule_code": 437,
                "hit_pat": "提高认知力|提高注意力|改善记忆|提高记忆|提高学习专注力|提升记忆|强化记忆力|助力记忆",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-6",
                "rule_name": "视力类",
                "rule_code": 439,
                "hit_pat": "叶黄素|视疲劳|近视|白内障|青光眼",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-7",
                "rule_name": "睡眠类&缓解体力疲劳",
                "rule_code": 440,
                "hit_pat": "叶黄素|缓解疲劳|抗疲劳|恢复身体机能|改善睡眠|助眠|消除疲劳|减轻疲劳|消除疲劳|马上精力旺|增强身体强度|治疗打鼾|止鼾",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-8",
                "rule_name": "促进排铅",
                "rule_code": 442,
                "hit_pat": "排铅",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-9",
                "rule_name": "对皮肤有功效",
                "rule_code": 443,
                "hit_pat": "胶原蛋白口服液|去痘|祛痘|痤疮|祛斑|消除斑点|斑立净|消斑|保持皮肤光泽|治疗脓疱|治疗癣|治脚气|治皮炎|治疗毛囊炎|治疗传染性湿疹|治疗皮肤感染|治疗皮肤糜烂|防过敏|改善皮肤面部痉挛|治疗刀伤|患处|缓解冻疮|缓解冻伤|治疗烧伤|治疗烫伤|治疗疮痈|治疗丘疹",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-10",
                "rule_name": "促进泌乳",
                "rule_code": 445,
                "hit_pat": "月子米酒|路路通|促进泌乳|催乳|通乳|催奶|通奶",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-11",
                "rule_name": "提高缺氧耐受力",
                "rule_code": 446,
                "hit_pat": "深海鱼油|供氧不足|缺氧|补氧",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-12",
                "rule_name": "减肥",
                "rule_code": 448,
                "hit_pat": "瘦身|减肥|身材恢复|减体重|想要哪瘦就哪瘦|将肥肉转化为瘦肉|左旋肉碱|减脂|体重不反弹|可完全替代正常饮食|塑形效果|变瘦|想要体重-|告别游泳圈化",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-13",
                "rule_name": "改善营养性贫血",
                "rule_code": 450,
                "hit_pat": "贫血",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-14",
                "rule_name": "中医相关（功效+病症词）",
                "rule_code": 452,
                "hit_pat": "解肌退热|除烦止渴|调和中药|提升人体气血能量|促进气血运行|活血|清热去火|凉血|止血|益气|补中|补真气|体寒",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-15",
                "rule_name": "内脏类（主要为脾、肝、胃黏膜）",
                "rule_code": 454,
                "hit_pat": "修五脏|益肺止渴|益肾|益脾和胃|肝细胞再生|治疗化学性肝损伤|脂肪肝|肝硬化|脾虚|肝纤维化|清肝|保肝|养肝|护肝|解肝毒|保护胃黏膜",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-16",
                "rule_name": "骨骼类",
                "rule_code": 462,
                "hit_pat": "重建软骨|修护磨损软骨|软骨生成剂|刺激软骨生长|治疗骨损伤|治疗关节痛|治疗骨痛|增加骨密度|骨骼强壮|养骨加固",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-17",
                "rule_name": "改善生长发育",
                "rule_code": 463,
                "hit_pat": "改善生长发育|提高认知力|促进大脑发育|促进生长发育",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-18",
                "rule_name": "美容类",
                "rule_code": 467,
                "hit_pat": "消除黑眼圈|消除眼袋|祛脂肪粒|抗衰老|改善衰老|做不老女人|淡化黑色素|去除眼袋|去除法令纹|淡斑|美容治疗|抑制络氨酸酶活性|延缓衰老|淡化黑色素|抑制黑色素|可根除黄褐斑|修护受损肌肤|预防长痘|改善各种面部肌肤问题|清除黑头|抗皮肤衰老|抗暗黄|抗色斑|抗皱|清除黑头|抗皮肤衰老|抗暗黄|抗色斑|抗皱|排毒|养颜|消除妊娠纹",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-19",
                "rule_name": "耳鼻喉类",
                "rule_code": 468,
                "hit_pat": "清咽|止咳|咽喉肿痛|治疗慢性咽炎|治鼻炎|酒糟鼻|治疗咽炎",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-20",
                "rule_name": "妇科类",
                "rule_code": 470,
                "hit_pat": "乳房胀痛|月经不调|姨妈不规律|妇科疾病|宫寒|乳腺增生",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-21",
                "rule_name": "精神神经类",
                "rule_code": 472,
                "hit_pat": "精神障碍|抗抑郁|抗焦虑|神经损害|痉挛抽搐|偏头痛",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-22",
                "rule_name": "体味类",
                "rule_code": 474,
                "hit_pat": "腋臭|体臭|阴臭",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-23",
                "rule_name": "头发类",
                "rule_code": 475,
                "hit_pat": "脱发|毛囊激活|斑秃|黑发|乌发|生发",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-24",
                "rule_name": "排毒类",
                "rule_code": 473,
                "hit_pat": "解毒|清血毒|消除肌体毒性反应|吸附并排除各种对人体有害的毒素|缓解烟毒|缓解霾毒",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-25",
                "rule_name": "大脑类",
                "rule_code": 471,
                "hit_pat": "缓解脑力疲劳|缓解大脑衰老|提高智力|提高考试成绩|补脑|安神健脑|脑黄金|老年痴呆",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-26",
                "rule_name": "肿瘤癌症类",
                "rule_code": 469,
                "hit_pat": "抗癌|防癌|肿瘤|放疗|化疗",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-27",
                "rule_name": "心脑血管类",
                "rule_code": 466,
                "hit_pat": "软化血管|血脉通畅|净透血管|抗动脉粥样硬化|减缓动脉粥样硬化|保护心肌细胞|降低血液黏度|防止血液凝固|促进血液循环|预防脑溢血|抗血栓|缓解头晕头昏|预防/治疗心脑血管等疾病|修复血管和神经|清除血管垃圾和毒素",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-28",
                "rule_name": "其他",
                "rule_code": 465,
                "hit_pat": "庤|痔疮|四肢麻木|富贵包|前列腺|血管凸起|静脉曲张|痛风|尿频尿急尿不尽|辅助戒烟|抗雾霾|抑制多种病菌|调节体内酸碱度|解决手脚冰凉|醒酒|解酒|主治|马上尿的畅|调节内分泌失调|可以替代胰岛素等降糖类药物|可替代安眠药|恢复青春|延年益寿|对辐射危害有辅助保护功能",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
                "rule_idx": "B-29",
                "rule_name": "GLP-1",
                "rule_code": 464,
                "hit_pat": "GLP-1|司美格鲁肽|利拉鲁肽",
                "exemption_pat": "宠物|医院|实验室|实测|报告|数据引用|百度|百科|百度|谷歌|文献|医典|薄荷健康|质检报告|CMA|CNAS|研究所|专利|本草纲目",
                "keywords_pat": "",
                "cate_scope": "default"
            },
            {
        "rule_idx": "C-1",
        "rule_name": "药品类禁用词",
        "rule_code": 461,
        "hit_pat": "处方|医用|疗效|药方|械字号|药字号|消炎|抗炎|除菌|祛疤|抗生素|临床观察|无斑|刺激中枢神经|调节荷尔蒙|干扰激素|补充雌性激素|补充雄性激素",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-2",
        "rule_name": "细胞类禁用词",
        "rule_code": 460,
        "hit_pat": "加速伤口愈合|DNA细胞活化|优化细胞结构|细胞再生|细胞增殖和分化|促进胶原蛋白再生|修复扩张微细血管|排出淋巴|改善毛细血管状态|促进淋巴液循环",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-3",
        "rule_name": "内分泌类禁用词",
        "rule_code": 459,
        "hit_pat": "内分泌|增进免疫系统的功能|提高免疫力|新代谢|人体代谢|平衡荷尔蒙|防止卵巢及子宫的功能紊乱|改善营养性贫血",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-4",
        "rule_name": "化妆品宣传禁用词",
        "rule_code": 458,
        "hit_pat": "提高肌肤抗刺激|化解死细胞|记忆力|换肤|更新肌肤|平皱|破坏黑色素|破坏黑色素细胞|防蓝光|抗疲劳|速白|一洗白|越晒越白",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-5",
        "rule_name": "疗效禁用词",
        "rule_code": 457,
        "hit_pat": "治疗高血压|预防高血脂|辅助降血脂|治疗鸡皮",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-6",
        "rule_name": "细菌类禁用词",
        "rule_code": 456,
        "hit_pat": "祛除.{0,8}菌|去除.{0,8}菌|去除.{0,8}虫",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-7",
        "rule_name": "修复组合病理性描述禁用词",
        "rule_code": 455,
        "hit_pat": "修复肌肤炎症|修复红血丝|修复受损细胞|修复人体断裂纤维组织|修复毛囊",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-8",
        "rule_name": "化妆品医疗禁用词",
        "rule_code": 453,
        "hit_pat": "人寡肽|EGF|Epidermal Growth Factor|表皮生长因子|防敏|脱敏|医学护肤|药物护肤|助眠|淡化白斑|药妆|医美|药物化妆品",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-9",
        "rule_name": "中医类禁用词",
        "rule_code": 451,
        "hit_pat": "止血|活血|补血|止痛|解毒|排毒|去除体内毒素|伤口愈合清除毒素|祛风|利尿|安神|防癌|抗癌|降血压|养脑|延缓更年期|吸附铅汞|延年益寿|青春永驻|理气|行气|益气|清热解毒|驱寒解毒|清热祛湿|促进血液循环|生肌肉|帮助胃胀蠕动|治疗失眠",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-10",
        "rule_name": "疾病禁用词",
        "rule_code": 449,
        "hit_pat": "抗癌|防癌|消浮肿|祛脂肪粒|毛囊激活|激活毛囊|消除斑点|降血压|美容治疗|修复刀伤|护理患处|淡化疤痕|缓解关节痛|减轻冻疮|舒缓冻伤|治疗烧伤|治疗烫伤|消除疮痈|消除丘疹|消除脓疱|去癣|去脚气|缓解皮炎|治疗毛囊炎|改善传染性湿疹|去除痤疮|治疗皮肤感染|治疗皮肤腐烂|治疗过敏|治疗妇科疾病|改善皮肤面部痉挛|改善脂溢性脱发|改善病变性脱发|减轻酒糟鼻|缓解痉挛抽搐|斑立净|治疗妊娠纹|改善斑秃|去除腋臭|改善体臭|消除阴臭|治疗高血压|溶解胆结石|溶解胆囊结石|排出肾结石|疏通血管堵塞|排出膀胱石|排出肾石|排出胆石|排出尿石|治疗痔疮|缓解四肢麻木|缓解骨痛|消除富贵包|缓解偏头痛|治疗前列腺|改善血管凸起|治疗静脉曲张|降低高血糖|消除乳腺增生|缓解痛风|改善尿频尿急尿不尽",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-11",
        "rule_name": "洗发护发类商品",
        "rule_code": 447,
        "hit_pat": "促进生发|增发|密发|毛发再生",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-12",
        "rule_name": "口腔清洁类商品（包括牙膏、牙粉、漱口水、口腔喷雾、冲牙器等）",
        "rule_code": 444,
        "hit_pat": "杀幽|抗幽|幽门螺旋杆菌",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-13",
        "rule_name": "口腔清洁类商品（包括牙膏、牙粉、漱口水、口腔喷雾）",
        "rule_code": 441,
        "hit_pat": "牙龈炎|氟斑牙|釉质发育不全|四环素牙|牙隐裂|牙髓坏死|根尖炎|牙周病|口疮|白色念珠菌病|单纯疱疹|疱疹|创伤性溃疡|口腔溃疡|牙龈萎缩|牙龈肿痛|牙龈出血|牙结石",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-14",
        "rule_name": "泡脚包、泡脚球类商品",
        "rule_code": 438,
        "hit_pat": "抗癌|防癌|消浮肿|祛脂肪粒|毛囊激活|激活毛囊|消除斑点|降血压|美容治疗|修复刀伤|护理患处|淡化疤痕|缓解关节痛|减轻冻疮|舒缓冻伤|治疗烧伤|治疗烫伤|消除疮痈|消除丘疹|消除脓疱|去癣|去脚气|缓解皮炎|治疗毛囊炎|改善传染性湿疹|去除痤疮|治疗皮肤感染|治疗皮肤腐烂|治疗过敏|治疗妇科疾病|改善皮肤面部痉挛|改善脂溢性脱发|改善病变性脱发|减轻酒糟鼻|缓解痉挛抽搐|斑立净|治疗妊娠纹|改善斑秃|去除腋臭|改善体臭|消除阴臭|治疗高血压|溶解胆结石|溶解胆囊结石|排出肾结石|疏通血管堵塞|排出膀胱石|排出肾石| 排出胆石|排出尿石|治疗痔疮|缓解四肢麻木|缓解骨痛|消除富贵包|缓解偏头痛|治疗前列腺|改善血管凸起|治疗静脉曲张|降低高血糖|消除乳腺增生|缓解痛风|改善尿频尿急尿不尽",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-15",
        "rule_name": "医学名人名字禁用词",
        "rule_code": 435,
        "hit_pat": "扁鹊|华佗|张仲景|孙思邈|李时珍",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-16",
        "rule_name": "使用夸张动作/表述来宣传功效",
        "rule_code": 431,
        "hit_pat": "大石化小|消除胆结石|100%不再犯|包断根|100%包根冶|此生不犯|绝99种鼓包等病症|灰甲当场掉|到死也不痒|皱纹橡皮擦|耳鸣当晚好|1亿年不牙痛|担保无效全家死光|终生无高皿唐|一万年不痛|死都不会痛|死都不会痒|去庤|去痔|小石化无",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    },
    {
        "rule_idx": "C-17",
        "rule_name": "通过不科学的对比虚假宣传功效",
        "rule_code": 430,
        "hit_pat": "比电焊还牢|比换皮快|比激光好",
        "exemption_pat": "",
        "keywords_pat": "",
        "cate_scope": "default"
    }
        ]
    for role in word_list:
        if re.search(role['hit_pat'], reply):
            is_format_error = 1 # 3. 包含违禁词
            return True
    return False