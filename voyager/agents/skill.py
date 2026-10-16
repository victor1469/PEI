import os

import voyager.utils as U
from langchain_openai import ChatOpenAI
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.schema import HumanMessage, SystemMessage
# from langchain.vectorstores import Chroma

from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


from voyager.prompts import load_prompt
from voyager.control_primitives import load_control_primitives


class SkillManager:
    def __init__(
        self,
        model_name="gpt-3.5-turbo",
        temperature=0,
        retrieval_top_k=5,
        request_timout=120,
        ckpt_dir="ckpt",
        resume=False,
    ):
        self.llm = ChatOpenAI(
            model_name="qwen2.5-coder:7b",
            temperature=temperature,
            openai_api_base="http://localhost:11434/v1",
            openai_api_key="local_test",
            request_timeout=10,  # 添加超时时间
            max_retries=1  # 减少重试次数
        )


        local_embeddings = OllamaEmbeddings(
            base_url="http://localhost:11434",
            model="bge-large"
        )


        self.vector_store = Chroma(
            collection_name="skill_library",
            embedding_function=local_embeddings,
            persist_directory="ckpt/local_qwen_run/skill_library"
        )

        U.f_mkdir(f"{ckpt_dir}/skill/code")
        U.f_mkdir(f"{ckpt_dir}/skill/description")
        U.f_mkdir(f"{ckpt_dir}/skill/vectordb")
        # programs for env execution
        self.control_primitives = load_control_primitives()
        if resume:
            print(f"\033[33mLoading Skill Manager from {ckpt_dir}/skill\033[0m")
            self.skills = U.load_json(f"{ckpt_dir}/skill/skills.json")
        else:
            self.skills = {}
        self.retrieval_top_k = retrieval_top_k
        self.ckpt_dir = ckpt_dir


        self.vectordb = Chroma(
            collection_name="skill_vectordb",
            embedding_function=OpenAIEmbeddings(),
            persist_directory=f"{ckpt_dir}/skill/vectordb",
        )
        assert self.vectordb._collection.count() == len(self.skills), (
            f"Skill Manager's vectordb is not synced with skills.json.\n"
            f"There are {self.vectordb._collection.count()} skills in vectordb but {len(self.skills)} skills in skills.json.\n"
            f"Did you set resume=False when initializing the manager?\n"
            f"You may need to manually delete the vectordb directory for running from scratch."
        )

    @property
    def programs(self):
        programs = ""
        for skill_name, entry in self.skills.items():
            programs += f"{entry['code']}\n\n"
        for primitives in self.control_primitives:
            programs += f"{primitives}\n\n"
        return programs

    def add_new_skill(self, info):
        if info["task"].startswith("Deposit useless items into the chest at"):
            # No need to reuse the deposit skill
            return
        program_name = info["program_name"]
        program_code = info["program_code"]
        
        # ============ OPTIMIZATION: Skip LLM description generation for simple tasks ============
        # Check if this is a simple task (program_name starts with "simple_")
        if program_name.startswith("simple_"):
            # For simple tasks, use a template description instead of calling LLM
            skill_description = f"async function {program_name}(bot) {{\n    // Simple task: {program_name.replace('simple_', '').replace('_', ' ')}\n}}"
            print(f"\033[33mSkill Manager using template description for {program_name}\033[0m")
        else:
            # For complex tasks, call LLM to generate description
            try:
                skill_description = self.generate_skill_description(program_name, program_code)
                print(
                    f"\033[33mSkill Manager generated description for {program_name}:\n{skill_description}\033[0m"
                )
            except Exception as desc_err:
                print(f"\033[33mSkill Manager failed to generate description: {desc_err}, using template\033[0m")
                skill_description = f"async function {program_name}(bot) {{\n    // {program_name}\n}}"
        # ============ OPTIMIZATION END ============


    def generate_skill_description(self, program_name, program_code):
        messages = [
            SystemMessage(content=load_prompt("skill")),
            HumanMessage(
                content=program_code
                + "\n\n"
                + f"The main function is `{program_name}`."
            ),
        ]
        skill_description = f"    // { self.llm(messages).content}"
        return f"async function {program_name}(bot) {{\n{skill_description}\n}}"

    def retrieve_skills(self, query):
        k = min(self.vectordb._collection.count(), self.retrieval_top_k)
        if k == 0:
            return []
        print(f"\033[33mSkill Manager retrieving for {k} skills\033[0m")
        docs_and_scores = self.vectordb.similarity_search_with_score(query, k=k)
        print(
            f"\033[33mSkill Manager retrieved skills: "
            f"{', '.join([doc.metadata['name'] for doc, _ in docs_and_scores])}\033[0m"
        )
        skills = []
        for doc, _ in docs_and_scores:
            skills.append(self.skills[doc.metadata["name"]]["code"])
        return skills
