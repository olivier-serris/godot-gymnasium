#nullable enable
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.Json;

namespace GodotGymnasium;

/// <summary>
/// Reads and sets an agent's [AgentParameter] properties (e.g. {"Speed": 200}).
/// The bridge saves them for the model and sets the ones passed by train.py; NNController sets them from the model.
/// </summary>
public static class AgentParameters
{
    /// Current value of each [AgentParameter] property of agent.
    public static Dictionary<string, object?> Get(IControllableAgent agent)
    {
        var values = new Dictionary<string, object?>();
        foreach (var p in Parameters.Find(agent, typeof(AgentParameterAttribute)).Values)
        {
            // The values are written as JSON into the model file and set back by NNController;
            // only bool, number and string types come back unchanged.
            bool isJsonRoundTripSafe = p.PropertyType.IsPrimitive || p.PropertyType == typeof(string);
            if (!isJsonRoundTripSafe || !p.CanWrite)
                throw new InvalidOperationException(
                    $"[AgentParameter] {agent.GetType().Name}.{p.Name}: must be a bool, a number or a string, with a public setter");
            values[p.Name] = p.GetValue(agent);
        }
        return values;
    }

    /// Sets each [AgentParameter] property of agent named in json. requireAll: json must name them all.
    /// source: where json comes from, shown in the error message.
    public static void Set(IControllableAgent agent, string json, string source, bool requireAll) =>
        Parameters.Set(agent, typeof(AgentParameterAttribute), json, source, requireAll);
}

/// <summary>
/// Finds the public properties of an object marked with an attribute, and sets them from JSON.
/// Used by AgentParameters ([AgentParameter]) and GymEnv ([Export]).
/// </summary>
internal static class Parameters
{
    public static Dictionary<string, PropertyInfo> Find(object target, Type attribute) =>
        target.GetType().GetProperties(BindingFlags.Public | BindingFlags.Instance)
            .Where(p => p.IsDefined(attribute, inherit: true))
            .ToDictionary(p => p.Name);

    /// Sets each property marked with attribute and named in json (e.g. {"Speed": 200}).
    /// An unknown name throws. requireAll: every marked property must be in json.
    /// source: where json comes from, shown in the error message.
    public static void Set(object target, Type attribute, string json, string source, bool requireAll)
    {
        var props = Find(target, attribute);
        using var doc = JsonDocument.Parse(json);
        var values = doc.RootElement.EnumerateObject().ToDictionary(e => e.Name, e => e.Value);

        string expected = $"{target.GetType().Name} has [{string.Join(", ", props.Keys)}]";
        foreach (var name in values.Keys)
            if (!props.ContainsKey(name))
                throw new InvalidOperationException($"{source}: unknown parameter '{name}', {expected}");
        if (requireAll && values.Count != props.Count)
            throw new InvalidOperationException($"{source} has [{string.Join(", ", values.Keys)}], {expected}");

        foreach (var (name, value) in values)
        {
            var p = props[name];
            object? v;
            try { v = value.Deserialize(p.PropertyType); }
            catch (Exception e) when (e is JsonException or NotSupportedException)
            {
                throw new InvalidOperationException($"{source}: {target.GetType().Name}.{name} = {value} is not a {p.PropertyType.Name}");
            }
            p.SetValue(target, v);
        }
    }
}
