# frozen_string_literal: true

require_relative "knowledg_ai_client"

client = KnowledgAiClient.new
client.upload(File.expand_path("../../examples/orion.txt", __dir__))
first = client.ask("When does Orion launch?")
second = client.ask("What is its budget?", session_id: first.fetch("session_id"))

[[first, "June"], [second, "seven"]].each do |turn, expected|
  source = turn.fetch("citations").first
  raise "Incorrect answer" unless turn.fetch("answer").include?(expected)
  raise "Missing evidence" unless source.fetch("filename") == "orion.txt" && source.fetch("quote").include?(expected)

  puts "#{turn.fetch('answer')} — #{source.fetch('filename')}"
end
