# Claude Code — project context

<!-- cloude-code-toolbox:mcp-skills-awareness-begin -->

### MCP & Skills awareness (Claude Code ToolBox)

_Last synced: 2026-12-19T22:58:32.263Z._

- **Full report:** `.claude/cloude-code-toolbox-mcp-skills-awareness.md` in this workspace (auto-overwritten on each scan). Use it as ground truth for configured servers and skill folders.
- **MCP:** For **live tools** in Claude Code, enable the matching server via `/mcp`. Servers are configured in `~/.claude.json` (user) and `.mcp.json` (project).
- **When the user’s task matches a server** (e.g. Confluence work and a **Confluence** / **Atlassian** MCP is listed), **prefer that server id** and plan on tool use—not only file search.
- **Skills:** Folders below contain `SKILL.md`; attach or cite paths in chat when relevant.

#### Workspace MCP

- `c:\Users\hp\dropout-ews\.mcp.json` _(workspace: dropout-ews)_ — _file missing_

_No active workspace servers in mcp.json._

#### User MCP

- `C:\Users\hp\.claude.json` — _no servers defined_

_No active user-scoped servers in mcp.json._

#### Project skills

_None found (or no workspace open)._

#### User skills

_None found._

<!-- cloude-code-toolbox:mcp-skills-awareness-end -->

---

## Student Dropout Early-Warning System — قواعد ثابتة لكل جلسة

المرجع الكامل: `HANDOFF.md` (اقرأه أول كل جلسة). **الفرع: `emad`**: اشتغل واعمل push عليه بس. ممنوع تعمل push على `aws` أو `main`، والدمج على `aws` بيكون بـ Pull Request.

### 🔒 قواعد ما بتنكسر (من HANDOFF القسم 2 + اللي صار بعدها)
1. **ممنوع فتح أو قراءة `data/processed/test.csv` بأي طريقة** (ولا `cat` ولا `head` ولا hash ولا pandas)، **باستثناء `src/error_analysis.py`، اللي بيقرأ الـ features فقط ويعتمد على `test_predictions.csv`**. وحتى بهاد الاستثناء: ما في أي تقييم جديد، وما في أي قرار للموديل أو الـ threshold مبني عليه.
2. **`src/final_eval.py` انشغّل مرة وحدة بتاريخ 2026-12-20، وممنوع يتشغّل مرة ثانية** (حتى مع `--force`). أي مرحلة جاية (error analysis، التطبيق، التقرير) بتستخدم:
   - `reports/test_predictions.csv` (`row` و`y_true` و`score` و`prediction`، و`row` هو رقم الصف بـ test.csv)
   - `reports/tables/final_*.csv`، و`models/final_model.joblib`، أو `build_final_model()` من `src/final_model.py`
3. **ما تشغّل `src/split.py`** لأنه بيكتب فوق `test.csv`. `train.csv` محفوظ بـ git، والـ split ثابت.
4. أي preprocessing لازم يكون **جوّا `Pipeline`** (`make_pipeline` بـ `models.py`)، وما في fit على كل الداتا.
5. `SEED = 42` بكل مكان فيه عشوائية (من `config.py`).
6. أي تجربة جديدة بتسجّل نتيجتها بـ `log(...)` من `experiment_log.py`، **حتى لو فشلت**.
7. ما تعدّل أي سكربت موجود بدون إذن صريح. الإضافات بتكون بملفات جديدة.
8. **ما تعمل commit**، المستخدم بيعمله باسمه (بيان المساهمة بيعتمد على git history). اقترح رسالة بس.
9. إذا طلع فرق بالأرقام عن HANDOFF أو صار خطأ: وقف واشرح السبب المحتمل.

### 🖥️ البيئة
- Windows بيمنع ملفات sklearn (`.pyd`) جوّا `.venv` ("An Application Control policy has blocked this file")، فالـ Python على Windows ما بيشتغل للمشروع.
- **شغّل كل إشي على WSL (Ubuntu) بـ `.venv-wsl/`**. ومن Git Bash: اكتب الأوامر بـ script بالـ scratchpad وشغّله بـ `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash /mnt/c/.../script.sh`، لأنه inline بيبلع `$VAR`.
- النسخ مثبتة: numpy 2.5.5، pandas 3.1.2، scikit-learn 1.10.0.
- `core.autocrlf=true` على مستوى المشروع. بعد ما تشغّل على WSL، الجداول والصور بتطلع "modified" بسبب CRLF/LF، فافحص التغيير الحقيقي بـ `git diff --ignore-cr-at-eol`.

### 📌 القرارات وأسبابها (من HANDOFF القسم 3)
| القرار | السبب |
|---|---|
| المستخدم: المرشد الأكاديمي **وقت التسجيل**، والهدف `dropout = (Target == "Dropout")` (32.1%) | هاد تعريف المشكلة |
| حذف 12 عمود تبع الفصلين | **Leakage**: مش معروفين وقت التسجيل (`2nd sem approved` لحاله AUC 0.853) |
| حذف `Nacionality` | 97.6% قيمة وحدة، ومعلومته موجودة بـ `International` |
| One-hot للفئوي بـ `min_frequency=0.01` | أكواد بدون ترتيب، وفئات نادرة كثير |
| الإبقاء على الـ outliers | قيم حقيقية (العمر أقوى feature) |
| الـ EDA على الـ train بس | عشان الـ test ما يأثر على القرارات |
| Enrolled = 0 | ⚠️ limitation بالتقرير |
| **الموديل: Logistic Regression (C=0.1)** | متعادل مع RF وSVM، بس أبسط، وبدون overfitting، وبينفسّر |
| **Threshold = 0.20** (من `decision.json`، ما ينكتب بالكود) | أقل تكلفة لـ 5·FN + FP على الـ OOF |
| Imputation جوّا الـ pipeline | بدونه الموديل بيكرش على أي قيمة ناقصة |
| 23 feature (8 categorical، 8 binary، 7 numeric) بتصير 92 عمود | `config.ENROLLMENT_FEATURES` (HANDOFF غلطان لما بيقول "9 categorical") |
| `Tuition fees` و`Debtor` توقيتهم مشكوك فيه | حذفهم بينزّل الـ AUC من 0.821 لـ 0.768 (exp6)، وهاد limitation |

### 🏁 النتيجة النهائية على الـ test (للرجوع إليها، ممنوع تعيد حسابها من test.csv)
- n = 885. ROC-AUC 0.841 (95% CI 0.812–0.868)، وPR-AUC 0.752. بالـ threshold 0.20: precision 0.479، وrecall 0.866، وFN=38 وFP=268، والتكلفة 458. الـ Baseline تكلفته 1420، و"إنذار للكل" 601.
- Brier 0.142 مقابل 0.218 بدون مهارة. الـ calibration تقريبية: الـ score بين 0.2 و0.4 بيبالغ بحوالي 4–5 نقاط، وبين 0.6 و0.8 بيقلّل (والـ bins صغيرة).
