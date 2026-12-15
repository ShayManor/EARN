# Online RL Must Earn Control of the Robot

Shay Manor and Aniket Bera, Purdue University. [arXiv:2612.19296](https://arxiv.org/abs/2612.19296)

![EARN blends the policy's command with the controller's, and the policy's share rises with each completed lap](assets/earn_method.png)

EARN trains a reinforcement learning policy on the robot, starting from the controller the robot already runs. The robot executes a blend of the policy's command and the controller's command. The policy's share of that blend, its authority, rises one step after each lap the robot completes and falls two steps after each lap it fails. On a Boston Dynamics Spot, the policy doubles the speed of a tuned pure pursuit controller in 75 laps of practice, at speeds where that controller crashes on every lap. On a simulated quadruped, quadrotor, and manipulator, EARN is the fastest of five methods.

![Spot training lap 6 on the oval track](assets/earn_lap6_trace.png)

Logged positions from Spot on a 15.68 m oval, seed 42. An X marks where Spot left the corridor and the lap stopped. In their first 13 training laps DFLF, CHEQ, and IBRL crash 7, 9, and 8 times, and EARN's first crash is on lap 23.

This repository contains the method, the four baselines, the three simulated robots, the Spot hardware runner, and every run file behind the paper's results. Setup, figure, and rerun commands are in `reproduction.txt`.

```bibtex
@misc{manor2026onlinerlearncontrol,
      title={Online RL Must Earn Control of the Robot},
      author={Shay Manor and Aniket Bera},
      year={2026},
      eprint={2612.19296},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.19296},
}
```

Apache 2.0.
