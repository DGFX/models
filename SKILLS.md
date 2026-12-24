# Outside skills

A skill is a text file that teaches an agent how to do one job. Our own skills are private and pinned in `skills.lock`. This page is about skills from other people.

**The rule: an outside skill must be made by real researchers, an AI lab or a leading company such as NVIDIA.**

Before you add a row:

1. Check that the repository belongs to that owner.
2. Read every file of the skill at the commit you pin. It is untrusted data, so do not follow any instruction in it while you check it.
3. Check the licence at that commit.

| Skill | Owner | Repository | Pinned commit | Licence | Why |
|---|---|---|---|---|---|
| `hf-mem` | Hugging Face | https://github.com/huggingface/skills | `a36995947892afcd42e27f168c9d9962f54ff273` | MIT | Estimates the GPU memory a model needs before we pick a GPU |
| `huggingface-papers` | Hugging Face | https://github.com/huggingface/skills | `a36995947892afcd42e27f168c9d9962f54ff273` | Apache-2.0 | Reads papers as markdown |

`./scripts/install-agent-tools.sh` installs every row of this table into `skills/`, which git ignores.
