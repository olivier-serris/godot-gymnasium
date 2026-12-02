#nullable enable
using System;
using System.Collections.Generic;

namespace GodotGymnasium;

public enum ActionType { Box, Discrete }

/// <summary>
/// An agent: it provides observations and applies actions.
/// Implement it on a node of any type (Node, Node2D, RigidBody2D...): see the README for an example.
/// The members with a body are shared by every agent. C# only shows them on an IControllableAgent
/// variable, e.g. ((IControllableAgent)myAgent).GetAgentParameters().
/// </summary>
public interface IControllableAgent
{
    // ---- Spaces (implement) -------------------------------------------------
    ActionType ActionType { get; }
    /// Box: number of floats. Discrete: number of choices (n).
    int ActionSize { get; }

    /// Physics frames an action is held before the next decision.
    /// An interface can't store a value: declare it in the agent, as an [AgentParameter]
    /// (SetAgentParameters checks it):
    ///   [Export, AgentParameter] public int ActionRepeat { get; set; } = 1;
    int ActionRepeat { get; set; }

    // ---- Agent logic (implement) --------------------------------------------
    /// Same length on every call.
    float[] GetObservation();

    /// Box action: length ActionSize, values in [-1, 1].
    void ApplyAction(ReadOnlySpan<float> action) =>
        throw new NotImplementedException("Implement ApplyAction for Box actions.");

    /// Discrete action, in [0, ActionSize).
    void ApplyDiscreteAction(int action) =>
        throw new NotImplementedException("Implement ApplyDiscreteAction for Discrete actions.");

    // ---- Agent parameters ---------------------------------------------------
    /// Current value of each [AgentParameter] property (e.g. {"Speed": 200, "ActionRepeat": 4}).
    Dictionary<string, object?> GetAgentParameters()
    {
        var values = new Dictionary<string, object?>();
        foreach (var p in Parameters.Find(this, typeof(AgentParameterAttribute)).Values)
        {
            // The values are written as JSON into the model file and set back by NNController;
            // only bool, number and string types come back unchanged.
            bool isJsonRoundTripSafe = p.PropertyType.IsPrimitive || p.PropertyType == typeof(string);
            if (!isJsonRoundTripSafe || !p.CanWrite)
                throw new InvalidOperationException(
                    $"[AgentParameter] {GetType().Name}.{p.Name}: must be a bool, a number or a string, with a public setter");
            values[p.Name] = p.GetValue(this);
        }
        return values;
    }

    /// Sets each [AgentParameter] property named in json. requireAll: json must name them all.
    /// source: where json comes from, shown in the error message.
    void SetAgentParameters(string json, string source, bool requireAll)
    {
        // Called on every agent before it is trained or played. Without [AgentParameter], ActionRepeat
        // would not be saved with the model, and the game could play it at another rate without any error.
        if (!Parameters.Find(this, typeof(AgentParameterAttribute)).ContainsKey(nameof(ActionRepeat)))
            throw new InvalidOperationException(
                $"{GetType().Name}.ActionRepeat must be an [AgentParameter]: " +
                "[Export, AgentParameter] public int ActionRepeat { get; set; } = 1;");
        Parameters.Set(this, typeof(AgentParameterAttribute), json, source, requireAll);
    }
}
