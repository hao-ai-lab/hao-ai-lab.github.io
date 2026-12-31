+++
summary = "Interactive real-time video generation and directing with FastVideo."
title = "Into the Dreamverse: Vibe Directing in FastVideo"
date = 2026-03-15T12:00:00-08:00
authors = ["FastVideo Team"]
author = "FastVideo Team"
ShowReadingTime = true
draft = false
contentClass = "post-content-justified"
[cover]
    image = "img/dreamverse.png"
    relative = true
    alt = "Into the Dreamverse: Vibe Directing in FastVideo"
    caption = "Into the Dreamverse: Vibe Directing in FastVideo"
    hidden = true
+++

{{< socialBadges github="hao-ai-lab/FastVideo" demo="https://dreamverse.fastvideo.org/" slack="https://join.slack.com/t/fastvideo/shared_invite/zt-3sbq6wr37-TozNr4xtGHOoa4byxFXmPg" discord="https://discord.gg/Dm8F2peD3e" >}}

**TL;DR:** Our new real-time inference stack in FastVideo enables [Dreamverse](https://dreamverse.fastvideo.org/), a prototype for a new interface where users can **vibe direct** their own “multiverse” of videos. 

{{<youtube fKLUoI8hnIA>}}

AI video generation is already good enough to make a convincing clip. But real creative work is not about getting a clip in one shot. It’s about iteration. An idea appears, you test it: keep the subject, change the camera angle, continue the scene, and try again. The problem is that ideas move faster than generations. **If every attempt takes minutes, the creative loop breaks**; your imagination moves on before the video does.

We think there is a better interface for AI video generation, which is why we created [**Dreamverse**](https://dreamverse.fastvideo.org/), an interface that enables a new workflow called **vibe directing**. 

Vibe directing is to video what vibe coding is to software. Instead of rewriting giant prompts from scratch, you talk to the system in natural language and steer the video through *fast* revision. Keep the subject, change the background, slow the camera, or anything else! Rather than jamming everything into a single prompt, iterate with multiple simple prompts. 

This kind of workflow is only possible when video generation is done in real-time. Current video generation models like Sora take 1-2 minutes to generate a 5s 1080p clip. We can do it in [**~4.55 seconds on a single GPU**](https://haoailab.com/blogs/fastvideo_realtime_1080p/). In other words, our inference stack in FastVideo can generate a clip faster than you can watch it. This capability completely changes the feel of video generation inference; it stops feeling like a passive experience and **starts feeling like directing your own scenes**. This allows us to create a longer 30-second scene that unfolds as a chain of these 5-second clips, while keeping a chat window open so you can keep directing in real time.


This matters because serious video creation is almost never perfect on the first try. A shot may look off. Motion may break halfway through. Characters may drift between frames. In addition, creators may have multiple versions of a scene and want to play them out to determine which is better. In practice, creators are constantly making small adjustments and trying again. When revisions are slow, it’s much more difficult to explore many ideas. However, when the next result comes back almost immediately, it becomes possible to quickly try many ideas rather than just one. Better creative work comes from a faster feedback loop, not just a better model.

We think this is where video generation is going: a way to direct the video as it unfolds. The best systems will not just generate impressive clips. They will let people explore ideas at the speed of their imagination.

That is what vibe directing is all about. Step into the Dreamverse today with our [demo](https://dreamverse.fastvideo.org/).

### **Powered by K2-V2**

We are excited to annouce that Dreamverse is powered by [K2-V2](https://ifm.ai/k2/), a 360-open foundation model that pairs strong general-purpose language capabilities with integrated long-context understanding and tool-augmented workflows. 

### **Acknowledgement**

We thank [NVIDIA](https://www.nvidia.com/en-us/), [Instituite for Foundation Models](https://ifm.ai/), [MBZUAI](https://mbzuai.ac.ae/) for supporting our development, and [Lightricks](https://www.lightricks.com/) for creating and open-sourcing LTX-2 to the community. We are also excited to co-announce that NVIDIA's [Dynamo](https://docs.nvidia.com/dynamo/dev/user-guides/diffusion/fastvideo) recently added support for FastVideo as a backend. Stay tuned for more developments as this collaboration continues\!




### **The Team**

**Core contributors:** [Will Lin*](https://solitarythinker.github.io/), [Matthew Noto*](https://github.com/RandNMR73), [Junda Su*](https://davids048.github.io/), [Yechen Xu*](https://github.com/XOR-op), [Peiyuan Zhang*](https://github.com/jzhang38) (* equal contribution)  
**Contributors:** [Shao Duan](https://github.com/shaoxiongduan), [Minshen Zhang](https://alexzms.github.io), [Loay Rashid](https://github.com/loaydatrain), [Kevin Lin](https://github.com/kevin314)  
**UI:** [Tina Mai](https://tinabmai.com/)  
**Tech leads:** [Will Lin](https://solitarythinker.github.io/), [Hao Zhang](https://haozhang.ai/)  
**Advisors:** [Hao Zhang](https://haozhang.ai/) (corresponding), [Danyang Zhuo](https://danyangzhuo.com/), [Eric Xing](https://www.cs.cmu.edu/~epxing/), [Zhengzhong Liu](https://hunterhector.github.io/)


### **Learn More**

- [FastVideo Documentation](https://haoailab.com/FastVideo/)
- [FastVideo Roadmap for 26Q1](https://github.com/hao-ai-lab/FastVideo/issues/899)

*Note: Dreamverse is not yet pushed to the public branch of FastVideo as we are still cleaning up the code.*
