Cloud Concepts Question #1
What is the core economic model of cloud computing, and how does it differ from owning your own servers?

The core economic model of cloud computing is pay-as-you-go. It means that instead of buying physical computers and servers, we rent virtual machines from cloud providers like AWS, Azure, or Google Cloud. We can choose the resources we need, such as CPU, RAM, and GPU, increase or decrease them depending on our needs, and stop using them when we no longer need them. We pay for the resources we use.

On the other hand, when we own our servers, we have to purchase the hardware, find a place to keep it, and take care of everything ourselves, including maintenance, electricity, cooling, and software updates.

In my opinion, owning servers can be more economical for some businesses with predictable workloads, but cloud computing can be a better option for businesses that need flexibility and don't want to invest in expensive hardware upfront.


Cloud Concepts Question #2
What is the difference between vertical scaling and horizontal scaling? Give a concrete example of when you might choose each.

Vertical scaling is when we have one computer or virtual machine and need to increase its computing power by adding more CPU, RAM, or GPU resources. In other words, we upgrade the existing machine.

Horizontal scaling is different. Instead of upgrading one machine, we add more machines or virtual machines with similar specifications and distribute the workload between them.

**Scenario 1:** When a web application grows from 1,000 to 100,000 users, we need horizontal scaling. We can add more virtual machines to handle more users at the same time and provide enough capacity for everyone.

**Scenario 2:** When model training requires a faster GPU and more RAM, we need vertical scaling. We can upgrade the existing machine with more powerful resources.

**Scenario 3:** When a data pipeline needs to process 10,000 files instead of 10, we need horizontal scaling. We can distribute the processing work across multiple machines.



Cloud Concepts Question #3
Before writing your definitions, classify each item in the list below as IaaS, PaaS, SaaS, or BaaS. One sentence of reasoning is enough for each.

**IaaS (Infrastructure as a Service)** provides virtual machines and other computing resources. The cloud provider manages the physical infrastructure, while we are responsible for managing the operating system, installing software, applying updates, and configuring our applications. An example is Azure Virtual Machines.

**PaaS (Platform as a Service)** provides a platform where we can develop and run our applications without managing the underlying infrastructure. We mainly focus on our application code and configuration.

**SaaS (Software as a Service)** is ready-to-use software that users can access over the internet. An example is Gmail.

**BaaS (Backend as a Service)** provides ready-to-use backend components through APIs, such as databases, authentication, and file storage. An example is Supabase.

**Service classifications:**
- Gmail — SaaS
- Azure Virtual Machines — IaaS
- AWS S3 — IaaS
- GitHub Codespaces — SaaS
- Snowflake — SaaS
- Supabase — BaaS

Cloud Concepts Question #4
What is a managed data platform like Databricks or Snowflake, and how does it differ from using a cloud provider like AWS or GCP directly? What do you gain, and what do you give up?

A managed data platform like Databricks or Snowflake is a specialized platform that provides ready-to-use tools for data engineering, data analytics, and machine learning.

For example, Databricks provides tools for data engineering, analytics, and machine learning, while Snowflake is a cloud platform for storing, processing, and analyzing data.

Compared to using AWS, Azure, or GCP directly, managed data platforms are easier to get started with because many tools and services are already pre-configured. This saves time, reduces infrastructure management, and allows developers to start working faster.

However, there are some disadvantages. You have less flexibility and control because you depend on the tools and features provided by the platform. This can also create vendor dependency.

Cloud providers like AWS and GCP offer more flexibility and control, but you may need to spend more time configuring and managing the infrastructure yourself.


Cloud Concepts Question #5
The lesson describes a situation where the cloud is probably not the right choice. What is that situation?

Cloud computing is probably not the right choice when we have a small project that can easily run on our own computer. For example, if I have a simple Python script that processes a small CSV file, I don't need to use AWS or pay for cloud services. I can run the code locally, which saves money and time and avoids unnecessary infrastructure setup.


Cloud Landscape Question #1
Name the three hyperscalers. For each, write one sentence describing its primary strength and the type of organization most likely to use it.
### The Three Hyperscalers

**1. Amazon Web Services (AWS)**

AWS is one of the largest cloud providers and offers a very wide range of cloud services, including compute, storage, databases, and machine learning. It is used by organizations of all sizes, including large enterprises and corporations.

**2. Google Cloud Platform (GCP)**

GCP's main strengths are data analytics, machine learning, and integration with Google's tools. It is a good choice for organizations that work with large amounts of data and have significant analytics needs.

**3. Microsoft Azure**

Azure's main strength is its integration with the Microsoft ecosystem, including Windows Server, Active Directory, and Microsoft 365. It is especially suitable for large organizations that already use Microsoft products and services.


Cloud Landscape Question #2
### Why did the course switch from Azure to Supabase?

**1. Access**

Supabase is easier for beginners to access and set up. Students can create their own projects without needing an enterprise invitation or complicated authentication. Azure is a powerful platform, but it can be more complex for people who are just starting to learn cloud computing and data analytics.

**2. Pedagogical fit**

Supabase uses PostgreSQL, which allows students to work with a real relational database and learn SQL. This makes it a good choice for learning database concepts and practicing data management.

**3. Pipeline coherence**

Supabase is a good fit for building the course's ETL pipeline. Students will use it to store raw weather data in the `weather_raw` table and processed data in the `weather_enriched` table throughout the upcoming weeks.

**Personal reflection:**

I think when choosing a cloud tool for a new project, we should consider the project's requirements, cost, accessibility, and ease of use. We don't always need the biggest or most powerful cloud platform. It's better to choose a tool that fits the project and allows us to work efficiently.

Cloud Landscape Question #3
### Cloud Landscape Question 3

**1. Storing 10 TB of image files**

The service category is Object Storage. We can use AWS S3, Google Cloud Storage, or Azure Blob Storage to store and retrieve image files.

**2. Running an ML training job on a GPU**

The service category is Compute. We can use AWS EC2, Google Compute Engine, or Azure Virtual Machines to rent a machine with a GPU, run the training job, and shut it down when finished.

**3. Hosting an automatically scaling Web API**

The service category is Serverless Compute. We can use AWS Lambda, Google Cloud Run, or Azure Functions to host an API that scales based on traffic.

**4. Sending structured data to a large language model**

The service category is LLM API. We can use AWS Bedrock, Google Vertex AI, or Azure OpenAI Service to send data to a language model and receive a text response.

### Cloud Landscape Question #4

**My example: Weather Data Analysis Pipeline**

I would build a weather data pipeline using the Open-Meteo API to collect weather data. I would use AWS S3 for object storage to save raw data, Python and Pandas to process it, and Supabase PostgreSQL to store the processed data for further analysis.

**Benefits of consolidating to one provider:**

Using one cloud provider can make infrastructure easier to manage. It can also simplify billing and provide better integration between services.

**Trade-offs:**

However, using only one provider can reduce flexibility. We might lose access to specialized tools or services offered by other providers, and we could become more dependent on one vendor.

I think the best choice depends on the project's requirements, budget, and complexity. For some projects, using one provider is more convenient, while for others, combining services from different providers can offer better functionality and flexibility.