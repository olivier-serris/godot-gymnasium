#nullable enable
using System;

namespace GodotGymnasium;

public enum ActionType { Box, Discrete }

/// <summary>
/// An agent: it provides observations and applies actions.
/// Implement it on a node of any type (Node, Node2D, RigidBody2D...): see the README for an example.
/// How often it decides is not the agent's choice: that is GymEnv.ActionRepeat, saved in the model.
/// </summary>
public interface IControllableAgent
{
    // ---- Spaces -------------------------------------------------------------
    ActionType ActionType { get; }
    /// Box: number of floats. Discrete: number of choices (n).
    int ActionSize { get; }

    // ---- Agent logic --------------------------------------------------------
    /// Same length on every call.
    float[] GetObservation();

    // Implement the one that matches ActionType. The other one keeps its default body, which throws.
    // A method with another signature builds too, and the default body throws at the first step.

    /// Box action: length ActionSize, values in [-1, 1].
    void ApplyAction(ReadOnlySpan<float> action) =>
        throw new NotImplementedException($"{GetType().Name}: implement ApplyAction(ReadOnlySpan<float> action) for Box actions");

    /// Discrete action, in [0, ActionSize).
    void ApplyDiscreteAction(int action) =>
        throw new NotImplementedException($"{GetType().Name}: implement ApplyDiscreteAction(int action) for Discrete actions");
}
