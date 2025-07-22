

# Emergency System

A multi-unmanned aerial vehicle (UAV) based emergency response system that utilizes reinforcement learning algorithms for decision-making and resource allocation.

## Project Overview

This project aims to simulate and optimize the collaborative behavior of multiple UAVs in emergency situations. The system employs reinforcement learning algorithms (e.g., MAPPO) to optimize path planning, user association, and energy efficiency for drones.

### Key Features

- **Multi-UAV Collaboration**: Supports multiple reinforcement learning algorithms (e.g., MAPPO-Greedy, MAPPO-BR, MAPPO-Coalition).
- **Environment Simulation**: Simulates drone communications and user demands in disaster scenarios.
- **Performance Evaluation**: Provides visual analysis of metrics such as throughput, energy consumption, and energy efficiency.

## Project Structure

- `algorithms.py`: Defines reinforcement learning algorithms and neural network models.
- `env.py`: Implements the emergency response environment and associated computational logic.
- `simulate.py`: Runs the simulation and generates visualizations.
- `results/`: Stores the visual charts of the simulation results.

## Installation and Execution

### Dependencies

Ensure the following dependencies are installed:

- Python 3.x
- NumPy
- PyTorch
- Matplotlib

### Installation Steps

1. Clone the repository:
   ```bash
   git clone https://gitee.com/buzhimingLF/emergency_-system
   ```
2. Install dependencies:
   ```bash
   pip install numpy torch matplotlib
   ```
3. Run the simulation:
   ```bash
   python simulate.py
   ```

## Usage Example

Execute the following command to start the simulation and generate result visualizations:

```bash
python simulate.py --num_uavs 5 --num_users 20 --num_episodes 1000
```

## Contribution Guidelines

Contributions to code and documentation are welcome! Please follow these steps:

1. Fork the repository.
2. Create a new branch.
3. Commit your changes.
4. Submit a Pull Request.

## License

This project is licensed under the MIT License. For details, please refer to the LICENSE file.