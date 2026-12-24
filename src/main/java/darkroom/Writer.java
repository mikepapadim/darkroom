package darkroom;

import java.io.IOException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import org.jboss.logging.Logger;

import com.qxotic.jinfer.langchain4j.JinferChatModel;

import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import io.smallrye.mutiny.Multi;
import io.smallrye.mutiny.subscription.MultiEmitter;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.ws.rs.POST;
import jakarta.ws.rs.Path;
import jakarta.ws.rs.Produces;

/** Turns a short idea into a description. A language model in jinfer, on the CPU, so that the GPU stays free for the painter. */
@ApplicationScoped
@Path("/api/describe")
public class Writer {

    private static final Logger LOG = Logger.getLogger("Darkroom");
    static final int LONGEST_IDEA = 300;
    private static final SystemMessage RULES = SystemMessage.from("""
            You turn a short idea into the description of one photograph, for a program that paints pictures.
            Keep everything the idea says: every thing, number, colour, place and style in it. Never drop one, and never swap one for something similar.
            If the idea is in another language, translate it first; a thing with a name of its own, such as an instrument, a dish or a building, keeps that name.
            If the idea names no style, make it a photograph. Add only what is missing: how the main thing looks, what is around it, one light source, the lens or the view, the mood.
            Write 40 to 60 words of plain, flowing English, the main thing first. Say only what the eye can see: no smells, sounds or feelings, and never what is not there.
            No people unless the idea has them. No writing or signs, unless the idea asks for words; then keep those words in "quotes".
            Answer with the description only.""");

    public record Idea(String text) {
    }

    /** @param text the next piece of the description */
    public record Words(String text, String stage, boolean done, String problem) {
    }

    private final ExecutorService thread = Executors.newSingleThreadExecutor(Thread.ofPlatform().name("writer").daemon().factory());
    private final Monitor monitor;
    private JinferChatModel model; // only the writer thread touches it

    Writer(Monitor monitor) {
        this.monitor = monitor;
    }

    @POST
    @Produces("application/x-ndjson")
    public Multi<Words> describe(Idea idea) {
        String text = idea.text() == null ? "" : idea.text().strip();
        if (text.isEmpty() || text.length() > LONGEST_IDEA) {
            return Multi.createFrom().item(problem("Type a short idea first, up to " + LONGEST_IDEA + " letters."));
        }
        if (Studio.refused(text)) {
            return Multi.createFrom().item(problem("Darkroom does not make sexual pictures."));
        }
        return Multi.createFrom().<Words>emitter(emitter -> thread.execute(() -> {
            try {
                if (!emitter.isCancelled()) {
                    write(text, emitter);
                }
            } catch (Throwable e) {
                LOG.error("No description", e);
                emitter.emit(problem("The writer did not work: " + e.getMessage()));
            } finally {
                emitter.complete();
            }
        }));
    }

    private void write(String idea, MultiEmitter<? super Words> emitter) throws IOException, InterruptedException {
        if (model == null) {
            var file = Files.WRITER.get(part -> emitter.emit(stage("Downloading the writer once, 2.7 GB: " + Math.round(part * 100) + " %")));
            emitter.emit(stage("Waking the writer"));
            model = JinferChatModel.builder().modelPath(file).contextCapacity(2048).temperature(0.3).maxOutputTokens(200).thinking(false).build();
        }
        emitter.emit(stage("Writing"));
        long start = System.nanoTime();
        var request = ChatRequest.builder().messages(RULES, UserMessage.from(idea)).build();
        var failure = new Throwable[1];
        var end = new java.util.concurrent.CountDownLatch(1);
        model.streaming().chat(request, new StreamingChatResponseHandler() {
            @Override
            public void onPartialResponse(String piece) {
                emitter.emit(new Words(piece, null, false, null));
            }

            @Override
            public void onCompleteResponse(ChatResponse response) {
                LOG.infof("described in %.1f s on the CPU, %s", (System.nanoTime() - start) / 1e9, response.tokenUsage());
                end.countDown();
            }

            @Override
            public void onError(Throwable e) {
                failure[0] = e;
                end.countDown();
            }
        });
        end.await();
        if (failure[0] != null) {
            throw new IOException(failure[0].getMessage(), failure[0]);
        }
        monitor.took("describe", "jinfer", "CPU", System.nanoTime() - start);
        emitter.emit(new Words(null, null, true, null));
    }

    private static Words stage(String text) {
        return new Words(null, text, false, null);
    }

    private static Words problem(String text) {
        return new Words(null, null, true, text);
    }
}
